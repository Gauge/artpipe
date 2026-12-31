"""Perceptual distance to the known answer: VGG19 feature distance (LPIPS-style, without the learned linear
heads). Features at relu1_2, relu2_2 and relu3_2; per layer the mean squared difference from the reference
features, divided by the reference's own mean squared feature (a relative L2, so flat regions with no
activation cannot blow it up). The distance is the mean over layers: 0 is identical, and it is meaningful as a
difference or ratio between two outputs for the same reference. Torch loads on first use, from the VGG19 weights already installed for Gram-matrix
style evaluation (`models/vgg19-tv-in1k`, safetensors, BSD-3-Clause); the CPU is enough at bench sizes.

LPIPS and DISTS themselves are not used: their weights ship as pickled `.pth` files, which the project does not
load. This measure is a deliberately plain stand-in and is reported as `vgg_truth`.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

WEIGHTS = "models/vgg19-tv-in1k/model.safetensors"
TAPS = (3, 8, 11)  # indices of relu1_2, relu2_2, relu3_2 in torchvision's vgg19().features
_STATE: dict = {}
_CACHE: OrderedDict = OrderedDict()
CACHE_SIZE = 6


def available(home: Path) -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception:
        return False
    return (Path(home) / WEIGHTS).is_file()


def _model(home: Path):
    if "m" not in _STATE:
        import torch
        import torchvision
        from safetensors.torch import load_file
        torch.set_num_threads(2)
        vgg = torchvision.models.vgg19()
        vgg.load_state_dict(load_file(str(Path(home) / WEIGHTS)), strict=False)
        net = vgg.features[: TAPS[-1] + 1].eval()
        for p in net.parameters():
            p.requires_grad_(False)
        _STATE["m"] = net
        _STATE["mean"] = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        _STATE["std"] = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return _STATE


def features(rgb: np.ndarray, home: Path):
    """uint8 (H, W, 3) -> list of feature maps (cached by content)."""
    import torch
    key = hashlib.sha1(np.ascontiguousarray(rgb).tobytes() + str(rgb.shape).encode()).hexdigest()
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    st = _model(home)
    x = torch.from_numpy(np.ascontiguousarray(rgb[..., :3])).permute(2, 0, 1)[None].float().div(255)
    x = (x - st["mean"]) / st["std"]
    out = []
    with torch.no_grad():
        for i, layer in enumerate(st["m"]):
            x = layer(x)
            if i in TAPS:
                out.append(x)
    _CACHE[key] = out
    while len(_CACHE) > CACHE_SIZE:
        _CACHE.popitem(last=False)
    return out


def distance(rgb_a: np.ndarray, rgb_ref: np.ndarray, home: Path) -> float:
    """Relative L2 feature distance of `rgb_a` from the reference `rgb_ref` (the known answer)."""
    fa, fb = features(rgb_a, home), features(rgb_ref, home)
    return float(np.mean([((a - b) ** 2).mean().item() / max((b ** 2).mean().item(), 1e-9) for a, b in zip(fa, fb)]))
