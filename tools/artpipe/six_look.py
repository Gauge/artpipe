"""One small picture of a step for a reviewer whose window refuses large ones."""

from pathlib import Path

HIGH, WIDE = 1000, 2000
ROWS = ("view_", "without_", "object_", "base_", "render_", "pose_", "seen_")


def small(pictures, dest):
    """All pictures side by side, in as many rows as fill the space best, at most 1000 px high."""
    from PIL import Image
    pictures = [Path(p) for p in pictures if Path(p).is_file()]
    if not pictures:
        return None
    with Image.open(pictures[0]) as first:
        shape = first.width / first.height
    many = len(pictures)
    rows = max(range(1, many + 1), key=lambda n: min(HIGH / n, WIDE / (-(-many // n)) / shape))
    across = -(-many // rows)
    high = int(min(HIGH / rows, WIDE / across / shape))
    sheet = Image.new("RGB", (max(1, int(high * shape)) * across, high * rows), (192, 192, 192))
    for n, path in enumerate(pictures):
        with Image.open(path) as image:
            one = image.convert("RGBA")
            one.thumbnail((sheet.width // across, high))
            sheet.paste(one, (n % across * (sheet.width // across), n // across * high), one)
    sheet.save(dest, quality=88)
    return dest


def looks(folder):
    """look.jpg beside the pictures of a step, and one in each layer's folder. Returns the files."""
    made = []
    for place in (folder, *sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("_"))):
        there = sorted(p for p in place.glob("*.png") if p.name != "sheet.png")
        chosen = [p for start in ROWS for p in there if p.name.startswith(start)][:16] or there[:16]
        if chosen and (one := small(chosen, place / "look.jpg")):
            made.append(one)
    return made
