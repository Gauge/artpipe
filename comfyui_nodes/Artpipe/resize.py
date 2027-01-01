"""Check Klein edit geometry before passing it to the built-in resize."""

from math import sqrt

from comfy_extras.nodes_post_processing import ImageScaleToTotalPixels


class ArtpipeScaleEditImage(ImageScaleToTotalPixels):
    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "ArtpipeScaleEditImage"
        schema.display_name = "Scale Edit Image (Artpipe)"
        return schema

    @classmethod
    def execute(cls, image, upscale_method, megapixels, resolution_steps):
        height, width = image.shape[1:3]
        scale = sqrt(megapixels * 1024 * 1024 / (width * height))
        if min(width, height) * scale / resolution_steps <= 0.5:
            raise ValueError(f"The {width}×{height} image at {megapixels:g} megapixels rounds to zero on the short edge. "
                             "Increase megapixels or pad the short edge of the input image before editing.")
        return super().execute(image, upscale_method, megapixels, resolution_steps)
