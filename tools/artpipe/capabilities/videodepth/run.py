"""Temporal or independent relative depth, with shared sprite normal derivation."""
from contextlib import ExitStack, suppress
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

import depth_map
import litsprite
from paths import contained, runtime_home, runtime_path
from render_lock import file_lock
from vid2sheet import png_sequence
import weight_pins
import step_measure
from .plan import check_shape, cpu_seconds, patches, ran_as, weights


def normalize(depth):
    if not np.isfinite(depth).all():
        raise ValueError("Non-finite video depth")
    span = np.ptp(depth)
    return (depth - depth.min()) / span if span else np.zeros_like(depth)


def _safe_vda_state_dict(weight_path: Path, home: Path | None = None) -> dict:
    """Load VDA weights strictly with weights_only=True and cache a verified safetensors copy."""
    import torch

    weight_path = Path(weight_path)
    if weight_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(weight_path), device="cpu")
    base = runtime_home if home is None else Path(home)
    if not weight_path.is_file() or not base.is_dir():
        return torch.load(weight_path, map_location="cpu", weights_only=True)

    from safetensors.torch import load_file, save_file

    source = weight_path.resolve(strict=True)
    cache_dir = contained(base, "data/artpipe/cache/vda")
    st_path = cache_dir / f"{source.stem}.safetensors"
    receipt_path = cache_dir / f"{source.stem}.sha256"

    def _cached(src_sha: str, src_bytes: int):
        if not (st_path.is_file() and receipt_path.is_file()):
            return None
        try:
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            exp_st = rec.get("safetensors_sha256")
            if (
                rec.get("source_sha256") != src_sha
                or rec.get("source_bytes") != src_bytes
                or not isinstance(exp_st, str)
                or len(exp_st) != 64
            ):
                return None
            st_sha, st_bytes = weight_pins.file_digest(base, st_path, expected=exp_st)
            if st_sha != exp_st or st_bytes != rec.get("safetensors_bytes"):
                return None
            return load_file(str(st_path), device="cpu")
        except (OSError, ValueError, TypeError, KeyError):
            return None

    src_sha, src_bytes = weight_pins.file_digest(base, source)
    hit = _cached(src_sha, src_bytes)
    if hit is not None:
        return hit

    with ExitStack() as stack:
        with suppress(OSError):
            cache_dir.mkdir(parents=True, exist_ok=True)
            stack.enter_context(file_lock(cache_dir / f"{source.stem}.lock", track=False))
        hit = _cached(src_sha, src_bytes)
        if hit is not None:
            return hit
        state_dict = torch.load(source, map_location="cpu", weights_only=True)
        tmp_st = None
        tmp_rec = None
        try:
            with suppress(OSError):
                with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".safetensors.tmp", delete=False) as fh:
                    tmp_st = Path(fh.name)
                save_file(state_dict, str(tmp_st), metadata={"source_sha256": src_sha})
                tmp_st.replace(st_path)
                tmp_st = None
                st_sha, st_bytes = weight_pins.file_digest(base, st_path, force=True)
                receipt = {
                    "source_sha256": src_sha,
                    "source_bytes": src_bytes,
                    "safetensors_sha256": st_sha,
                    "safetensors_bytes": st_bytes,
                }
                with tempfile.NamedTemporaryFile("w", dir=cache_dir, encoding="utf-8", suffix=".tmp", delete=False) as rfh:
                    tmp_rec = Path(rfh.name)
                    json.dump(receipt, rfh, indent=2, sort_keys=True)
                    rfh.write("\n")
                tmp_rec.replace(receipt_path)
                tmp_rec = None
        finally:
            if tmp_st is not None:
                tmp_st.unlink(missing_ok=True)
            if tmp_rec is not None:
                tmp_rec.unlink(missing_ok=True)
        return state_dict


def match(depth, target, pixels):
    """(scale, shift) that lays `depth` over `target` there. Pixels that disagree lose their weight. The ratio of
    spreads is used because a regression slope is always a little too small, which adds up over a clip."""
    x, y = depth[pixels], target[pixels]
    x, y = x[::len(x) // 50000 + 1], y[::len(y) // 50000 + 1]
    weight = np.ones_like(x)
    for _ in range(12):
        total = weight.sum()
        at_x, at_y = (weight * x).sum() / total, (weight * y).sum() / total
        spread = ((weight * (x - at_x) ** 2).sum() / total) ** .5
        scale = float(np.clip(((weight * (y - at_y) ** 2).sum() / total) ** .5 / max(spread, 1e-6), .25, 4))
        off = np.abs(y - at_y - scale * (x - at_x))
        weight = 1 / np.maximum(off, max(1.5 * float(np.median(off)), 1e-3))
    return scale, float(at_y - scale * at_x)


def level(depths, visible, align, frames=None):
    """One scale for the whole clip, taken from the subject only.

    DA3 stretches each frame to its own nearest and farthest point. On cutouts that is noise in the empty background, so the
    subject kept a few grey levels and pumped. Each frame is matched to the one before: on the pixels whose colour stayed
    the same where they span some depth, else by the range of what both show.
    """
    out, before = [], None
    for i, (depth, seen) in enumerate(zip(depths, visible, strict=True)):
        if align and before is not None:
            both = seen & before[1]
            if both.sum() >= 64:
                still = both
                if frames is not None:
                    still = both & (np.abs(frames[i].astype(np.int16) - frames[before[2]]).max(-1) < 12)
                if frames is not None and still.sum() >= max(64, .1 * both.sum()) and depth[still].std() >= .02:
                    scale, shift = match(depth, before[0], still)
                    depth = scale * depth + shift
                else:
                    low, high = np.percentile(depth[both], (10, 90))
                    want_low, want_high = np.percentile(before[0][both], (10, 90))
                    scale = np.clip((want_high - want_low) / max(high - low, 1e-3), .25, 4)
                    depth = want_low + (depth - low) * scale
        out.append(depth)
        if seen.any():
            before = depth, seen, i
    shown = [depth[seen] for depth, seen in zip(out, visible) if seen.any()]
    if not shown:
        return out
    low, high = np.percentile(np.concatenate(shown), (.5, 99.5))
    if high - low < 1e-3:                                            # flat, nothing to stretch
        low, high = 0, 1
    return [np.clip((depth - low) / (high - low), 0, 1).astype(np.float32) for depth in out]


def subject_side(visible):
    """Shorter side in pixels of the largest subject box of the clip."""
    sides = [min(np.ptp(axis) + 1 for axis in np.nonzero(seen)) for seen in visible if seen.any()]
    return max(sides, default=1)


def lean(net):
    """Let torch compute the picture attention without keeping its full table. Without this a clip took 13 GB of the card
    instead of 3, and the processor needed 10.6 GB of memory instead of 4.6. The depth differs by 0.02 % on average."""
    from types import MethodType

    def forward(self, x):
        import torch.nn.functional as F

        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))

    for module in net.modules():
        if any(kind.__name__ == "Attention" and "dinov2_layers" in kind.__module__ for kind in type(module).__mro__):
            module.forward = MethodType(forward, module)


def infer(step, frames, device):
    import torch

    model, easy, *_ = weights(step, [])
    paths = [str(runtime_path("packages/vda")), str(runtime_path(easy["path"]))]
    sys.path[:0] = paths
    try:
        from video_depth_anything.video_depth import VideoDepthAnything
    finally:
        for path in paths:
            sys.path.remove(path)
    net = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    net.load_state_dict(_safe_vda_state_dict(runtime_path(model["path"])))
    lean(net)
    net.to(device).eval()
    with torch.inference_mode():
        depth, _ = net.infer_video_depth(np.stack(frames)[..., :3], target_fps=None,
                                        input_size=step["resolution"], device=device, fp32=device == "cpu")
    return normalize(depth)


def on_card(step, frames):
    """(depth, None) from a worker of its own on the card, or (None, reason) when device=auto has to do without."""
    import segment
    import worker_run

    with tempfile.TemporaryDirectory(prefix="videodepth-") as tmp:
        tmp = Path(tmp)
        np.save(tmp / "frames.npy", np.stack(frames)[..., :3])
        (tmp / "job.json").write_text(json.dumps({key: step.get(key) for key in ("engine", "resolution", "device")}))
        worker_run.run([str(segment.ml_python()), "-I", str(Path(__file__).with_name("card.py")), str(tmp)],
                       segment._worker_env(), "video depth")
        reason = json.loads((tmp / "report.json").read_text())["reason"]
        return (None, reason) if reason else (np.load(tmp / "depth.npy"), None)


def temporal(step, frames):
    """(depth, where it ran and why). device=auto takes the card when enough of it is free, else the processor."""
    reason = None
    if step["device"] != "cpu":
        depth, reason = on_card(step, frames)
        if depth is not None:
            return depth, {"device": "cuda"}
        height, width = frames[0].shape[:2]
        low, high = cpu_seconds(patches(step["resolution"], width, height), len(frames))
        reason = f"{reason}. The processor did it instead, which takes about {low:.0f} to {high:.0f} s"
        print(f"videodepth: {reason}", file=sys.stderr, flush=True)
    return infer(step, frames, "cpu"), {"device": "cpu", **({"reason": reason} if reason else {})}


def run(step, dest, resolve, render):
    paths = png_sequence(resolve(step["input"]))
    if not paths:
        raise ValueError("Expected a PNG sequence")
    frames = []
    for path in paths:
        with Image.open(path) as im:
            if min(im.size) < 3 or (frames and im.size != size):
                raise ValueError("Use registered PNG frames of equal size, at least 3x3")
            size = im.size
            frames.append(np.asarray(depth_map.eight_bit(im).convert("RGBA")))
    visible = [frame[..., 3] > 0 for frame in frames]
    # Height runs from 0 to 1. The strength gives it a real thickness in pixels, or every normal points at the camera.
    # The blur calms the grain of the depth model.
    cfg = dict(litsprite.DEFAULTS, method="depth", stability=step["stability"], blur=1.2,
               strength=max(.01, step["relief"] * subject_side(visible)))
    if step["engine"] == "da3":
        depths = list(litsprite._depths(paths, size, dict(step, model="depth"), dest, render))
        ran = {}
    else:
        check_shape(step["resolution"], *size)
        depths, ran = temporal(step, frames)
        if observed := step_measure.current.get():
            observed.ran = ran_as(ran["device"])

    if any(d.shape != size[::-1] for d in depths):
        raise ValueError("Video depth dimensions do not match the source frames")
    if len(depths) and not any(d.any() for d in depths):
        raise ValueError("Video depth returned only black maps")
    depths = level(depths, visible, step["engine"] == "da3", frames)
    for folder in ("depth", "normal"):
        (dest / folder).mkdir()
    records = []
    previous = None
    for i, (frame, depth) in enumerate(zip(frames, depths, strict=True)):
        maps, previous = litsprite._frame(frame, cfg, depth, previous)
        record = {"source": paths[i].name}
        for output, key in (("depth", "height"), ("normal", "normal")):
            record[output] = f"{output}/{i:04d}.png"
            Image.fromarray(maps[key]).save(dest / record[output])
        records.append(record)
    path = dest / "clip.json"
    path.write_text(json.dumps({"size": size, "frames": records, "depth": "white is near",
                                "normal": cfg["convention"], **ran}, indent=2))
    return path


def warnings(step, dest):
    reason = json.loads((dest / "clip.json").read_text()).get("reason")
    return [reason] if reason else []
