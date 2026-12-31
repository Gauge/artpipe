"""One picture to a Gaussian splat with TripoSplat's own ComfyUI nodes."""
import json

import numpy as np
from PIL import Image

import mesh_subject
from capabilities.splat import preview
from .plan import FILES


DARK = 48        # of 255: a rim darker than this cannot be told from the black ground
RIM = 0.05, 0.6  # lifted when this share of the rim is that dark; a subject dark all over comes out cleaner as it is
LIFT = 70        # of 255: the darkest tone the model gets to see then
SH = 0.28209479177387814


def dark_rim(rgba):
    """Share of the subject's outline that would vanish on black."""
    from scipy import ndimage
    solid = np.pad(rgba[..., 3] > 127, 1)
    reach = max(2, round(max(solid.shape) / 256))
    rim = (solid & ~ndimage.binary_erosion(solid, iterations=reach))[1:-1, 1:-1]
    return float((rgba[..., :3].max(axis=2)[rim] < DARK).mean()) if rim.any() else 0.0


def lifted(rgba):
    out = rgba.astype(np.float32)
    out[..., :3] = LIFT + out[..., :3] * (255 - LIFT) / 255
    return np.rint(out).astype(np.uint8)


def restore(path):
    """Take the lift out of the splat's colours again."""
    raw = path.read_bytes()
    end = raw.index(b"end_header")
    start = raw.index(b"\n", end) + 1
    lines = [line.split() for line in raw[:end].decode("ascii").splitlines()]
    count = next(int(p[2]) for p in lines if p[:2] == ["element", "vertex"])
    kinds = {"float": "<f4", "float32": "<f4", "uchar": "u1"}
    rows = np.frombuffer(raw, np.dtype([(p[2], kinds[p[1]]) for p in lines if p[:1] == ["property"]]), count, start).copy()
    for name in ("f_dc_0", "f_dc_1", "f_dc_2"):
        tone = (0.5 + SH * rows[name] - LIFT / 255) * 255 / (255 - LIFT)
        rows[name] = (tone.clip(0, None) - 0.5) / SH
    path.write_bytes(raw[:start] + rows.tobytes() + raw[start + rows.nbytes:])


def graph(step, image):
    """`image` has the subject cut out by its transparency."""
    nodes = {}

    def node(kind, **inputs):
        nodes[str(len(nodes) + 1)] = {"class_type": kind, "inputs": inputs}
        return [str(len(nodes)), 0]

    picture = node("LoadImage", image=str(image))
    mask = node("InvertMask", mask=[picture[0], 1])     # LoadImage gives 1 where the picture is clear
    square = node("TripoSplatPreprocessImage", image=picture, mask=mask, erode_radius=1, size=1024)
    cond = node("TripoSplatConditioning", image=square,
                clip_vision=node("CLIPVisionLoader", clip_name=FILES["vision"]),
                vae=node("VAELoader", vae_name=FILES["vae"]))
    model = node("UNETLoader", unet_name=FILES["model"], weight_dtype="default")
    latent = node("KSampler", model=model, positive=cond, negative=[cond[0], 1], latent_image=[cond[0], 2],
                  seed=step["seed"], steps=20, cfg=3.0, sampler_name="dpmpp_2m", scheduler="simple", denoise=1.0)
    splat = node("VAEDecodeTripoSplat", samples=latent, vae=node("VAELoader", vae_name=FILES["decoder"]),
                 num_gaussians=step["gaussians"], seed=step["seed"])
    node("SaveGLB", mesh=node("SplatToFile3D", splat=splat, format="ply"), filename_prefix="artpipe/splat")
    return nodes


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    with Image.open(source) as im:
        low, high = im.convert("RGBA").getchannel("A").getextrema()
    if not high:
        raise ValueError("The picture is fully transparent")
    if low >= 128:
        source = render(mesh_subject.graph(None, source)).rename(dest / "subject.png")
    with Image.open(source) as im:
        rgba = np.asarray(im.convert("RGBA"))
    dark = dark_rim(rgba)
    lift = RIM[0] < dark < RIM[1]
    if lift:
        source = dest / "lifted.png"
        Image.fromarray(lifted(rgba)).save(source)
    raw = render(graph(step, source))
    path = dest / "object.ply"
    raw.rename(path)
    if lift:
        restore(path)
    look = dict(size=320, frames=8, fps=6, arc=315, yaw=0, pitch=10, fov=35, min_opacity=0, up="-y")
    _, stats = preview.render(look, path, dest / "preview.webp")
    (dest / "splatgen.json").write_text(json.dumps(
        {"gaussians": step["gaussians"], "bytes": path.stat().st_size,
         "dark_rim": round(dark, 3), "lifted": lift, "preview": stats}, indent=2, allow_nan=False))
    return path
