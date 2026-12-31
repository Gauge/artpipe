"""Makers for export blocks."""
import shutil


def font(options, rng, out):
    """One of the open fonts pinned for the battery. Only the letters asked for are new, so its hash may repeat."""
    from paths import runtime_home
    fonts = sorted((runtime_home / "data/artpipe/battery/fonts").glob("*.ttf"))
    return shutil.copyfile(rng.choice(fonts), out / "font.ttf")


font.repeats = True
