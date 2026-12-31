"""Read accepted own_liked fixtures without a dependency on the renderer."""
import json
from pathlib import Path

from PIL import Image


def _image(path, mode):
    with Image.open(path) as image:
        return image.convert(mode)


def load_case(folder, *, variant="staged"):
    """Return (picture, layers, true_hidden_area, recipe).

    Layers are in draw order. Cutout fixtures have a background, contact
    shadow, subject and foreground. Each overlay includes a straight-alpha
    patch. Legacy fixtures store the successive RGB edits as layer images.
    Truth records pair each overlay's mask with the RGB plate underneath it.
    For the one-pass picture, no registered layers or hidden area exist.
    """
    folder = Path(folder)
    recipe = json.loads((folder / "recipe.json").read_text())
    if recipe["schema"] not in {"artpipe.own_liked/1", "artpipe.own_liked/2"}:
        raise ValueError("Unsupported own_liked recipe version")
    if recipe["review"] != "accepted":
        raise ValueError(f"Case has not passed review: {folder.name}")
    if variant == "one_pass":
        return _image(folder / "one_pass.png", "RGB"), (), (), recipe
    if recipe["schema"] == "artpipe.own_liked/2":
        if variant not in ("staged", "composite"):
            raise ValueError(f"Unknown picture variant: {variant}")
        picture = _image(folder / "composite.png", "RGB")
        background = _image(folder / "background.png", "RGB")
        if background.size != picture.size:
            raise ValueError("Mismatched background canvas")
        layers = [{"name": "background", "image": background}]
        truth = []
        for name in ("contact_shadow", "subject", "foreground"):
            patch = _image(folder / f"{name}_layer.png", "RGBA")
            prior = _image(folder / f"under_{name}.png", "RGB")
            mask = patch.getchannel("A")
            if patch.size != picture.size or prior.size != picture.size:
                raise ValueError(f"Mismatched {name} canvas")
            layers.append({"name": name, "image": patch, "mask": mask, "patch": patch})
            truth.append({"under": name, "image": prior, "mask": mask})
        return picture, tuple(layers), tuple(truth), recipe
    if variant != "staged":
        raise ValueError(f"Unknown picture variant: {variant}")

    background = _image(folder / "background.png", "RGB")
    layers = [{"name": "background", "image": background}]
    truth = []
    for name in ("subject", "foreground"):
        mask = _image(folder / f"{name}_mask.png", "L")
        edited = _image(folder / f"{name}.png", "RGB")
        prior = layers[-1]["image"]
        if edited.size != prior.size or mask.size != prior.size:
            raise ValueError(f"Mismatched {name} canvas")
        patch = _image(folder / f"{name}_raw.png", "RGBA")
        if patch.size != prior.size:
            raise ValueError(f"Mismatched {name} patch")
        patch.putalpha(mask)
        truth.append({"under": name, "image": prior, "mask": mask})
        layers.append({"name": name, "image": edited, "mask": mask, "patch": patch})
    return layers[-1]["image"], tuple(layers), tuple(truth), recipe


def iter_cases(root, split, *, variant="staged"):
    """Read the requested setup split from the dataset index."""
    if split not in {"develop", "held_back"}:
        raise ValueError(f"Unknown setup split: {split}")
    root = Path(root).resolve()
    index = json.loads((root / "index.json").read_text())
    for setup in index["setups"]:
        if setup["split"] != split:
            continue
        for case in setup["cases"]:
            folder = (root / case).resolve()
            if not folder.is_relative_to(root):
                raise ValueError("Case path is outside dataset root")
            yield load_case(folder, variant=variant)
