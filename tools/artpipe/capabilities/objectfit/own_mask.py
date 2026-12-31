"""Separate a layer's own outline from other visible labels on the dressed sheet."""
from pathlib import Path

import numpy as np
from PIL import Image


def own_outline(picture, angle, mask):
    piece = Path(picture).parent
    folder = piece.parent/"_work"/"00-dressed"/"labels"/angle
    label = folder/(piece.name+".png")
    if not label.is_file():
        return mask

    def read(path):
        with Image.open(path) as im:
            marked = np.asarray(im.getchannel("A") if im.mode=="RGBA" else im.convert("L"))>127
        if marked.shape != mask.shape:
            raise ValueError(f"{piece.name} {angle}: registered label does not match the camera")
        return marked

    own = read(label)
    skin = np.zeros_like(mask)
    for path in folder.glob("*.png"):
        if path == label or path.stem == "figure":
            continue
        if path.stem in {"skin","forearm","hand","face","neck","arm","leg","foot"}:
            skin |= read(path)
    # Hidden cloth may follow its peeled drawing, never the outline of the
    # covering object. Exposed skin is positive evidence of a garment opening.
    return mask & (own | (read(picture) & ~skin))
