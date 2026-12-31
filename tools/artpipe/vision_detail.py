"""Pixel budgets and native detail crops shared by the vision clients."""
from math import floor, sqrt


# Endpoint-specific observations supplied with the maximum-detail brief.
ENDPOINT_PROFILES = {
    "qwen4-swift": (3584 * 32**2, "Reference endpoint profile (3584 image tokens, 32 px grid)"),
    "qwen3-vl-4b": (2048 * 32**2, "llama.cpp profile (2048 image tokens, 32 px grid)"),
}
LOCAL_PROFILE = (16777216, "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/"
                 "ebb281ec70b05090aa6165b016eac8ec08e71b17/preprocessor_config.json")
# Keep the whole composition when fitting retains at least this linear scale.
DETAIL_MIN_WHOLE_SCALE = 0.9


def profile(endpoint):
    if cap := endpoint.get("image_max_pixels"):
        return cap, endpoint.get("image_cap_source") or "endpoint image_max_pixels"
    return ENDPOINT_PROFILES.get((endpoint.get("model") or "").lower(), (None, None))


def open_image(source):
    from io import BytesIO
    from PIL import Image, ImageOps

    if isinstance(source, Image.Image):
        return source
    with Image.open(BytesIO(source) if isinstance(source, (bytes, bytearray)) else source) as image:
        return ImageOps.exif_transpose(image).copy()


def fit_size(size, cap):
    w, h = size
    if cap is None or w * h <= cap:
        return size
    scale = sqrt(cap / (w * h))
    width = min(cap, max(1, floor(w * scale)))
    return width, min(cap // width, max(1, floor(h * scale)))


def send_size(size, cap, max_side=None):
    size = fit_size(size, cap)
    if max_side and max(size) > max_side:
        size = tuple(max(1, n * max_side // max(size)) for n in size)
    return size


def needs_detail(size, cap):
    return cap is not None and cap < size[0] * size[1] * DETAIL_MIN_WHOLE_SCALE**2


def fit(image, cap, max_side=None):
    from PIL import Image

    size = send_size(image.size, cap, max_side)
    return image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)


def detail_box(image, cap):
    """Pick a native tile by mean edge strength measured on a small proxy."""
    from PIL import ImageFilter, ImageStat

    w, h = image.size
    tw, th = fit_size(image.size, cap)
    proxy = image.convert("L")
    proxy.thumbnail((256, 256))
    edges = proxy.filter(ImageFilter.FIND_EDGES)
    pw, ph = edges.size

    def score(box):
        x0, y0, x1, y1 = box
        left, top = min(pw - 1, x0 * pw // w), min(ph - 1, y0 * ph // h)
        right, bottom = max(left + 1, x1 * pw // w), max(top + 1, y1 * ph // h)
        region = edges.crop((left, top, right, bottom))
        if region.width > 2 and region.height > 2:
            region = region.crop((1, 1, region.width - 1, region.height - 1))
        return ImageStat.Stat(region).mean[0]

    return max(((x, y, x + tw, y + th) for y in ((h - th) // 2, 0, h - th)
                for x in ((w - tw) // 2, 0, w - tw)), key=score)


def prepare(prompt, images, cap, max_side=None):
    """Keep the indices of the original views and append labelled native detail."""
    images = tuple(images)
    views, details, labels = [], [], []
    for index, source in enumerate(images, 1):
        if isinstance(source, dict):
            views.append(source)
            continue
        image = open_image(source)
        if needs_detail(image.size, cap):
            box = detail_box(image, cap)
            details.append(fit(image.crop(box), cap, max_side))
            labels.append(f"Image {len(images) + len(details)} is a detail crop of image "
                          f"{index}, at pixel bounds {box} in the {image.width} × {image.height} original.")
        views.append(fit(image, cap, max_side))
    return (prompt + "\n\n" + " ".join(labels) if labels else prompt), views + details
