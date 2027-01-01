"""Registers the Artpipe template pack and its image input nodes."""

from .images import ArtpipeLoadImage, ArtpipeLoadPaintedImage
from .resize import ArtpipeScaleEditImage

NODE_CLASS_MAPPINGS = {"ArtpipeLoadImage": ArtpipeLoadImage, "ArtpipeLoadPaintedImage": ArtpipeLoadPaintedImage,
                       "ArtpipeScaleEditImage": ArtpipeScaleEditImage}
NODE_DISPLAY_NAME_MAPPINGS = {"ArtpipeLoadImage": "Load Image (Artpipe)",
                              "ArtpipeLoadPaintedImage": "Load Image and Paint Mask (Artpipe)"}
