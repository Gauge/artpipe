"""Image input for the Artpipe templates, using the stock loader for other formats."""

from pathlib import Path

import comfy.model_management
import folder_paths
from nodes import LoadImage
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch


USE_PAINTED = "Use the painted file"


def _gray(source):
    image = ImageOps.exif_transpose(source)
    if image.mode == "I" or image.mode.startswith("I;16"):
        pixels = np.asarray(image)
        transparent = image.info.get("transparency")
        mask = pixels == transparent if isinstance(transparent, int) else np.zeros(pixels.shape, dtype=bool)
        values = pixels.astype(np.float32) / 65535
        return np.repeat(values[..., None], 3, axis=-1), mask.astype(np.float32)
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255
    return rgba[..., :3], 1 - rgba[..., 3]


def _orient(array, orientation):
    # Match Pillow's EXIF transpose on the first two axes without quantizing RGB16.
    if orientation in (5, 6, 7, 8):
        array = array.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        array = array[:, ::-1]
    if orientation in (3, 4, 7, 8):
        array = array[::-1]
    return array


def _color_png16(path, source):
    import cv2

    array = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if array is None or array.dtype != np.uint16 or array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("Could not read this 16-bit color PNG. Export a standard RGB or RGBA PNG and load it again.")
    array = _orient(array, source.getexif().get(274))
    color = array[..., 2::-1]
    if array.shape[2] == 4:
        mask = 1 - array[..., 3].astype(np.float32) / 65535
    else:
        transparent = source.info.get("transparency")
        if isinstance(transparent, tuple):
            mask = (color == transparent).all(axis=-1).astype(np.float32)
        else:
            mask = np.zeros(color.shape[:2], np.float32)
    return color.astype(np.float32) / 65535, mask


class ArtpipeLoadImage(LoadImage):
    def load_image(self, image):
        path = Path(folder_paths.get_annotated_filepath(image))
        try:
            source = Image.open(path)
        except UnidentifiedImageError:
            return super().load_image(image)
        with source:
            if not getattr(source, "is_animated", False):
                grayscale = source.mode in ("1", "L", "LA") or source.mode.startswith("I;16") or (
                    source.format == "PNG" and source.mode == "I")
                if grayscale:
                    return self._tensors(*_gray(source))
                if source.format == "PNG":
                    with path.open("rb") as file:
                        is_16_bit = file.read(25)[24:25] == b"\x10"
                    if is_16_bit:
                        return self._tensors(*_color_png16(path, source))
        return super().load_image(image)

    @staticmethod
    def _tensors(pixels, mask):
        device = comfy.model_management.intermediate_device()
        # Retain the full 16-bit sample range even if intermediate_dtype is fp16.
        return tuple(torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0).to(device) for data in (pixels, mask))


class ArtpipeLoadPaintedImage(ArtpipeLoadImage):
    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        choices = spec["required"]["image"][0]
        spec["optional"] = {"original": ([USE_PAINTED, *choices], {"default": USE_PAINTED})}
        return spec

    @classmethod
    def VALIDATE_INPUTS(cls, image, original=USE_PAINTED):
        check = super().VALIDATE_INPUTS(image)
        if check is True and original != USE_PAINTED and not folder_paths.exists_annotated_filepath(original):
            return f"Original image file is missing ({original}). Choose the unpainted source."
        return check

    @classmethod
    def IS_CHANGED(cls, image, original=USE_PAINTED):
        marked = super().IS_CHANGED(image)
        return marked if original == USE_PAINTED else (marked, super().IS_CHANGED(original))

    def load_image(self, image, original=USE_PAINTED):
        marked, mask = super().load_image(image)
        if original == USE_PAINTED:
            return marked, mask
        pixels, _ = super().load_image(original)
        if pixels.shape != marked.shape or mask.shape != pixels.shape[:-1]:
            raise ValueError("The painted mask and the original image must have matching dimensions. Choose the "
                             "unpainted source as original and the mask editor's saved PNG as image.")
        return pixels, mask.to(device=pixels.device, dtype=pixels.dtype)
