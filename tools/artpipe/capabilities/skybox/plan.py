CONDITIONS = {"resources": "redraw=false needs 12288 MiB of VRAM and about 15 seconds."}
# Told of one picture partly covered, the model goes on from both sides. Told of a gap between two, it may leave them two.
GOES_ON = ("This is one single wide landscape picture. A flat magenta strip covers its middle. Take the strip away and paint what "
           "lies behind it: the same ground, background, buildings, water and sky go on without a break behind the strip, in the "
           "same light and style. {}")


def validate(step):
    if step["width"] % 32:
        raise ValueError("Skybox width must be a multiple of 32")


def needs(step):
    from registry import PLUGINS

    spec = PLUGINS["skybox"]["needs"]
    if not step["redraw"]:
        return {}
    return {"packages": spec["packages"] + ["cv2"],
            "nodes": spec["nodes"] + ["LoadImage", "ImageScale", "VAEEncode", "ReferenceLatent"]}
