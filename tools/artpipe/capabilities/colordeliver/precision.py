"""Read RGB(A) at native precision and check linear EXR exports."""
import json
import subprocess

import numpy as np
from PIL import Image


def exr(path):
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]))["streams"][0]
    fmt = stream["pix_fmt"]
    if fmt.replace("f16", "f32") not in ("gbrpf32le", "gbrapf32le"):
        raise ValueError("Expected RGB or RGBA OpenEXR")
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
                                   "-frames:v", "1", "-pix_fmt", fmt, "-f", "rawvideo", "-"])
    planes = np.frombuffer(raw, "<f2" if "f16" in fmt else "<f4").reshape(-1, stream["height"], stream["width"])
    return np.stack([planes[i] for i in ([2,0,1,3] if len(planes)==4 else [2,0,1])], axis=-1)


def read(path, alpha):
    ext = path.suffix.lower()
    if ext == ".exr":
        data = exr(path)
    elif ext in (".tiff", ".tif"):
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if page.photometric.name != "RGB":
                raise ValueError("Expected RGB TIFF")
            data = page.asarray()
            if page.planarconfig == 2:
                data = data.transpose(1,2,0)
    elif ext == ".png" and high_depth(path):
        import cv2
        data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if data is None or data.ndim != 3 or data.dtype != np.uint16:
            raise ValueError("Expected 16-bit RGB(A) PNG")
        data = data[:, :, [2, 1, 0, 3] if data.shape[2] == 4 else [2, 1, 0]]
    else:
        with Image.open(path) as im:
            if im.mode not in ("RGB", "RGBA"):
                raise ValueError("Supply RGB or RGBA frames")
            data = np.array(im)
    if data.ndim != 3 or data.shape[2] not in (3,4) or data.dtype.kind not in "uf":
        raise ValueError("Expected unsigned or float RGB(A)")
    label = str(data.dtype)
    if data.dtype.kind == "u":
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    if not np.isfinite(data).all():
        raise ValueError("Non-finite source colour")
    rgb = data[:, :, :3].astype(np.float32, order="C")
    a = data[:, :, 3:] if data.shape[2] == 4 else None
    if alpha == "premultiplied":
        if a is None:
            raise ValueError("Premultiplied input needs alpha")
        rgb = np.divide(rgb, a, out=np.zeros_like(rgb), where=a != 0)
    return rgb, a, label


def high_depth(path):
    with path.open("rb") as f:
        return f.read(25)[24:] == b"\x10"


def save(path, rgb, a, depth):
    if a is not None:
        # EXR uses associated linear pixels. Supply them explicitly to avoid
        # changing the result when FFmpeg negotiates alpha automatically.
        rgb = np.concatenate([rgb*a, a], axis=2)
    h, w, n = rgb.shape
    fmt = "gbrapf32le" if n == 4 else "gbrpf32le"
    order = [1,2,0,3] if n == 4 else [1,2,0]
    planes = np.ascontiguousarray(rgb.transpose(2,0,1)[order], dtype="<f4")
    args = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{w}x{h}"]
    output = ["-i", "-", "-frames:v", "1", "-c:v", "exr", "-format", depth, "-compression", "zip16", str(path)]
    flags = ["-alpha_mode", "premultiplied"] if n == 4 else []
    proc = subprocess.run(args + flags + output, input=memoryview(planes), stderr=subprocess.PIPE)
    if proc.returncode and flags and b"Unrecognized option 'alpha_mode'" in proc.stderr:
        # Older builds do not negotiate alpha and just encode the raw values.
        subprocess.run(args + output, input=memoryview(planes), check=True)
    elif proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace")[-600:])
    decoded = exr(path)
    if not np.isfinite(decoded).all() or not np.allclose(decoded, rgb, rtol=.001, atol=1e-7):
        raise ValueError("Linear EXR round trip failed")
    return dict(file=path.name, precision=depth, alpha="premultiplied" if a is not None else "none",
                minimum=rgb.min(axis=(0,1)).tolist(), maximum=rgb.max(axis=(0,1)).tolist(),
                max_error=float(np.max(np.abs(decoded-rgb))))
