"""Audited pure-PyTorch matting architectures loaded strictly via safetensors under `python -I`.

Architectures:
- BiRefNet (`swin_l` and `swin_t`): adapted from ZhengPeng7/BiRefNet (MIT License).
- BEN2 (`BEN_Base`): adapted from PramaLLC/BEN2 (MIT License).
  Both build on Swin Transformer (MIT License). Notices: THIRD_PARTY_NOTICES.md.
- PixelMatte (PRX-7B): `pixelmatte.py` (Apache-2.0).
- FeyNobg: loaded via `nobg` (`packages/altvisual/lib`, Apache-2.0) with `local_files_only=True`.

Never calls `torch.load`, `pickle`, `subprocess`, or remote-code loaders.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torchvision.ops import deform_conv2d

from cutout import picture_size, wide_trimap

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Shared Swin Transformer v1 backbone (used by BiRefNet Swin-L / Swin-T and BEN2)
# ---------------------------------------------------------------------------


class _Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int | None = None, out_features: int | None = None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def _window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class _WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: tuple[int, int], num_heads: int, qkv_bias: bool = True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        rel = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window_size[0] - 1
        rel[:, :, 1] += window_size[1] - 1
        rel[:, :, 0] *= 2 * window_size[1] - 1
        self.register_buffer("relative_position_index", rel.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        ws = self.window_size[0] * self.window_size[1]
        bias = self.relative_position_bias_table[self.relative_position_index.long().view(-1)].view(ws, ws, -1)
        bias = bias.permute(2, 0, 1).contiguous().to(dtype=attn.dtype)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.to(dtype=attn.dtype).unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        return self.proj(x)


class _SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, shift_size: int = 0, mlp_ratio: float = 4.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowAttention(dim, (window_size, window_size), num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))
        self.H = 0
        self.W = 0

    def forward(self, x: torch.Tensor, mask_matrix: torch.Tensor) -> torch.Tensor:
        b, _, c = x.shape
        h, w = self.H, self.W
        shortcut = x
        x = self.norm1(x).view(b, h, w, c)
        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        if pad_r or pad_b:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, hp, wp, _ = x.shape
        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted = x
            attn_mask = None
        xw = _window_partition(shifted, self.window_size).view(-1, self.window_size * self.window_size, c)
        aw = self.attn(xw, mask=attn_mask).view(-1, self.window_size, self.window_size, c)
        shifted = _window_reverse(aw, self.window_size, hp, wp)
        x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2)) if self.shift_size > 0 else shifted
        if pad_r or pad_b:
            x = x[:, :h, :w, :].contiguous()
        x = shortcut + x.view(b, h * w, c)
        return x + self.mlp(self.norm2(x))


class _PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = x.shape
        x = x.view(b, h, w, c)
        if (h % 2) or (w % 2):
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x = torch.cat([x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]], -1)
        return self.reduction(self.norm(x.view(b, -1, 4 * c)))


class _BasicLayer(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int, downsample: bool):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.blocks = nn.ModuleList(
            [
                _SwinBlock(dim=dim, num_heads=num_heads, window_size=window_size, shift_size=0 if i % 2 == 0 else window_size // 2)
                for i in range(depth)
            ]
        )
        self.downsample = _PatchMerging(dim) if downsample else None

    def forward(self, x: torch.Tensor, h: int, w: int):
        ws, ss = self.window_size, self.shift_size
        hp = int(math.ceil(h / ws)) * ws
        wp = int(math.ceil(w / ws)) * ws
        img_mask = torch.zeros((1, hp, wp, 1), device=x.device)
        cnt = 0
        for hs in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
            for ws_slice in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
                img_mask[:, hs, ws_slice, :] = cnt
                cnt += 1
        mw = _window_partition(img_mask, ws).view(-1, ws * ws)
        attn_mask = (mw.unsqueeze(1) - mw.unsqueeze(2)).masked_fill_((mw.unsqueeze(1) - mw.unsqueeze(2)) != 0, -100.0)
        for blk in self.blocks:
            blk.H, blk.W = h, w
            x = blk(x, attn_mask)
        if self.downsample is not None:
            return x, h, w, self.downsample(x, h, w), (h + 1) // 2, (w + 1) // 2
        return x, h, w, x, h, w


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 96):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        if w % self.patch_size[1]:
            x = F.pad(x, (0, self.patch_size[1] - w % self.patch_size[1]))
        if h % self.patch_size[0]:
            x = F.pad(x, (0, 0, 0, self.patch_size[0] - h % self.patch_size[0]))
        x = self.proj(x)
        wh, ww = x.size(2), x.size(3)
        return self.norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(-1, self.embed_dim, wh, ww)


class SwinBackbone(nn.Module):
    def __init__(self, embed_dim: int, depths: tuple[int, ...], num_heads: tuple[int, ...], window_size: int, *, include_stem: bool = False):
        super().__init__()
        self.include_stem = include_stem
        self.num_layers = len(depths)
        self.patch_embed = _PatchEmbed(4, 3, embed_dim)
        self.layers = nn.ModuleList(
            [
                _BasicLayer(
                    dim=int(embed_dim * (2 ** i)),
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    downsample=(i < self.num_layers - 1),
                )
                for i in range(self.num_layers)
            ]
        )
        self.num_features = [int(embed_dim * (2 ** i)) for i in range(self.num_layers)]
        for i in range(self.num_layers):
            self.add_module(f"norm{i}", nn.LayerNorm(self.num_features[i]))

    def forward(self, x: torch.Tensor):
        x = self.patch_embed(x)
        wh, ww = x.size(2), x.size(3)
        outs = [x.contiguous()] if self.include_stem else []
        x = x.flatten(2).transpose(1, 2)
        for i, layer in enumerate(self.layers):
            x_out, h, w, x, wh, ww = layer(x, wh, ww)
            x_out = getattr(self, f"norm{i}")(x_out)
            outs.append(x_out.view(-1, h, w, self.num_features[i]).permute(0, 3, 1, 2).contiguous())
        return tuple(outs)


# ---------------------------------------------------------------------------
# BiRefNet (Swin-L and Swin-T Lite)
# ---------------------------------------------------------------------------


class _DeformableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, bias: bool = False):
        super().__init__()
        ks = (kernel_size, kernel_size)
        self.stride = (stride, stride)
        self.padding = padding
        self.offset_conv = nn.Conv2d(in_channels, 2 * ks[0] * ks[1], kernel_size=ks, stride=self.stride, padding=padding, bias=True)
        self.modulator_conv = nn.Conv2d(in_channels, ks[0] * ks[1], kernel_size=ks, stride=self.stride, padding=padding, bias=True)
        self.regular_conv = nn.Conv2d(in_channels, out_channels, kernel_size=ks, stride=self.stride, padding=padding, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        return deform_conv2d(
            input=x,
            offset=offset,
            weight=self.regular_conv.weight.to(dtype=x.dtype),
            bias=None,
            padding=self.padding,
            mask=modulator,
            stride=self.stride,
        )


class _ASPPModuleDeformable(nn.Module):
    def __init__(self, in_channels: int, planes: int, kernel_size: int, padding: int):
        super().__init__()
        self.atrous_conv = _DeformableConv2d(in_channels, planes, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.atrous_conv(x)))


class _ASPPDeformable(nn.Module):
    def __init__(self, in_channels: int, out_channels: int | None = None, parallel_block_sizes=(1, 3, 7)):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        mid = 256
        self.aspp1 = _ASPPModuleDeformable(in_channels, mid, 1, padding=0)
        self.aspp_deforms = nn.ModuleList([_ASPPModuleDeformable(in_channels, mid, s, padding=s // 2) for s in parallel_block_sizes])
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, mid, 1, stride=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(mid * (2 + len(self.aspp_deforms)), out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.aspp1(x)
        deforms = [blk(x) for blk in self.aspp_deforms]
        x5 = F.interpolate(self.global_avg_pool(x), size=x1.shape[2:], mode="bilinear", align_corners=True)
        return self.relu(self.bn1(self.conv1(torch.cat((x1, *deforms, x5), dim=1))))


class _BiRefDecBlk(nn.Module):
    def __init__(self, in_channels: int = 64, out_channels: int = 64):
        super().__init__()
        inter = 64
        self.conv_in = nn.Conv2d(in_channels, inter, 3, 1, padding=1)
        self.relu_in = nn.ReLU(inplace=True)
        self.dec_att = _ASPPDeformable(in_channels=inter)
        self.conv_out = nn.Conv2d(inter, out_channels, 3, 1, padding=1)
        self.bn_in = nn.BatchNorm2d(inter)
        self.bn_out = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn_out(self.conv_out(self.dec_att(self.relu_in(self.bn_in(self.conv_in(x))))))


class _BiRefLatBlk(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _SimpleConvs(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, inter_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, 1, 1)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.conv1(x))


class _BiRefDecoder(nn.Module):
    def __init__(self, channels: list[int]):
        super().__init__()
        ic = 64
        self.ipt_blk5 = _SimpleConvs(2 ** 10 * 3, channels[0] // 8, inter_channels=ic)
        self.ipt_blk4 = _SimpleConvs(2 ** 8 * 3, channels[0] // 8, inter_channels=ic)
        self.ipt_blk3 = _SimpleConvs(2 ** 6 * 3, channels[1] // 8, inter_channels=ic)
        self.ipt_blk2 = _SimpleConvs(2 ** 4 * 3, channels[2] // 8, inter_channels=ic)
        self.ipt_blk1 = _SimpleConvs(2 ** 0 * 3, channels[3] // 8, inter_channels=ic)

        self.decoder_block4 = _BiRefDecBlk(channels[0] + channels[0] // 8, channels[1])
        self.decoder_block3 = _BiRefDecBlk(channels[1] + channels[0] // 8, channels[2])
        self.decoder_block2 = _BiRefDecBlk(channels[2] + channels[1] // 8, channels[3])
        self.decoder_block1 = _BiRefDecBlk(channels[3] + channels[2] // 8, channels[3] // 2)
        self.conv_out1 = nn.Sequential(nn.Conv2d(channels[3] // 2 + channels[3] // 8, 1, 1, 1, 0))

        self.lateral_block4 = _BiRefLatBlk(channels[1], channels[1])
        self.lateral_block3 = _BiRefLatBlk(channels[2], channels[2])
        self.lateral_block2 = _BiRefLatBlk(channels[3], channels[3])

        self.conv_ms_spvn_4 = nn.Conv2d(channels[1], 1, 1, 1, 0)
        self.conv_ms_spvn_3 = nn.Conv2d(channels[2], 1, 1, 1, 0)
        self.conv_ms_spvn_2 = nn.Conv2d(channels[3], 1, 1, 1, 0)

        n = 16
        self.gdt_convs_4 = nn.Sequential(nn.Conv2d(channels[0] // 2, n, 3, 1, 1), nn.BatchNorm2d(n), nn.ReLU(inplace=True))
        self.gdt_convs_3 = nn.Sequential(nn.Conv2d(channels[1] // 2, n, 3, 1, 1), nn.BatchNorm2d(n), nn.ReLU(inplace=True))
        self.gdt_convs_2 = nn.Sequential(nn.Conv2d(channels[2] // 2, n, 3, 1, 1), nn.BatchNorm2d(n), nn.ReLU(inplace=True))
        for i in range(2, 5):
            setattr(self, f"gdt_convs_pred_{i}", nn.Sequential(nn.Conv2d(n, 1, 1, 1, 0)))
            setattr(self, f"gdt_convs_attn_{i}", nn.Sequential(nn.Conv2d(n, 1, 1, 1, 0)))

    @staticmethod
    def _patches(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        sh, sw = target.shape[2:]
        batches = []
        for idx in range(x.shape[0]):
            cols = torch.split(x[idx], split_size_or_sections=sw, dim=-1)
            px = [p.unsqueeze(0) for col in cols for p in torch.split(col, split_size_or_sections=sh, dim=-2)]
            batches.append(torch.cat(px, dim=1))
        return torch.cat(batches, dim=0)

    def forward(self, features):
        x, x1, x2, x3, x4 = features
        pb = self._patches(x, x4)
        p4 = self.decoder_block4(torch.cat((x4, self.ipt_blk5(F.interpolate(pb, size=x4.shape[2:], mode="bilinear", align_corners=True))), 1))
        p4 = p4 * self.gdt_convs_attn_4(self.gdt_convs_4(p4)).sigmoid()
        _p3 = F.interpolate(p4, size=x3.shape[2:], mode="bilinear", align_corners=True) + self.lateral_block4(x3)

        pb = self._patches(x, _p3)
        p3 = self.decoder_block3(torch.cat((_p3, self.ipt_blk4(F.interpolate(pb, size=_p3.shape[2:], mode="bilinear", align_corners=True))), 1))
        p3 = p3 * self.gdt_convs_attn_3(self.gdt_convs_3(p3)).sigmoid()
        _p2 = F.interpolate(p3, size=x2.shape[2:], mode="bilinear", align_corners=True) + self.lateral_block3(x2)

        pb = self._patches(x, _p2)
        p2 = self.decoder_block2(torch.cat((_p2, self.ipt_blk3(F.interpolate(pb, size=_p2.shape[2:], mode="bilinear", align_corners=True))), 1))
        p2 = p2 * self.gdt_convs_attn_2(self.gdt_convs_2(p2)).sigmoid()
        _p1 = F.interpolate(p2, size=x1.shape[2:], mode="bilinear", align_corners=True) + self.lateral_block2(x1)

        pb = self._patches(x, _p1)
        _p1 = self.decoder_block1(torch.cat((_p1, self.ipt_blk2(F.interpolate(pb, size=x1.shape[2:], mode="bilinear", align_corners=True))), 1))
        _p1 = F.interpolate(_p1, size=x.shape[2:], mode="bilinear", align_corners=True)

        pb = self._patches(x, _p1)
        _p1 = torch.cat((_p1, self.ipt_blk1(F.interpolate(pb, size=x.shape[2:], mode="bilinear", align_corners=True))), 1)
        return self.conv_out1(_p1)


class BiRefNetModel(nn.Module):
    def __init__(self, variant: str = "swin_l"):
        super().__init__()
        if variant == "swin_t":
            self.bb = SwinBackbone(96, (2, 2, 6, 2), (3, 6, 12, 24), window_size=7)
            base_channels = [768, 384, 192, 96]
        else:
            self.bb = SwinBackbone(192, (2, 2, 18, 2), (6, 12, 24, 48), window_size=12)
            base_channels = [1536, 768, 384, 192]
        channels = [c * 2 for c in base_channels]
        self.cxt = channels[1:][::-1][-3:]
        self.squeeze_module = nn.Sequential(_BiRefDecBlk(channels[0] + sum(self.cxt), channels[0]))
        self.decoder = _BiRefDecoder(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2, x3, x4 = self.bb(x)
        _, _, h, w = x.shape
        x1_, x2_, x3_, x4_ = self.bb(F.interpolate(x, size=(h // 2, w // 2), mode="bilinear", align_corners=True))
        x1 = torch.cat([x1, F.interpolate(x1_, size=x1.shape[2:], mode="bilinear", align_corners=True)], dim=1)
        x2 = torch.cat([x2, F.interpolate(x2_, size=x2.shape[2:], mode="bilinear", align_corners=True)], dim=1)
        x3 = torch.cat([x3, F.interpolate(x3_, size=x3.shape[2:], mode="bilinear", align_corners=True)], dim=1)
        x4 = torch.cat([x4, F.interpolate(x4_, size=x4.shape[2:], mode="bilinear", align_corners=True)], dim=1)
        x4 = torch.cat(
            (
                *[
                    F.interpolate(x1, size=x4.shape[2:], mode="bilinear", align_corners=True),
                    F.interpolate(x2, size=x4.shape[2:], mode="bilinear", align_corners=True),
                    F.interpolate(x3, size=x4.shape[2:], mode="bilinear", align_corners=True),
                ][-len(self.cxt) :],
                x4,
            ),
            dim=1,
        )
        return self.decoder([x, x1, x2, x3, self.squeeze_module(x4)])


# ---------------------------------------------------------------------------
# BEN2 (PramaLLC/BEN2 Confidence Guided Matting)
# ---------------------------------------------------------------------------


def _ben_img2patches(x: torch.Tensor) -> torch.Tensor:
    # 'b c (hg h) (wg w) -> (hg wg b) c h w' with hg=2, wg=2
    b, c, H, W = x.shape
    h, w = H // 2, W // 2
    return x.view(b, c, 2, h, 2, w).permute(2, 4, 0, 1, 3, 5).contiguous().view(4 * b, c, h, w)


def _ben_patches2img(x: torch.Tensor) -> torch.Tensor:
    # '(hg wg b) c h w -> b c (hg h) (wg w)' with hg=2, wg=2
    n, c, h, w = x.shape
    b = n // 4
    return x.view(2, 2, b, c, h, w).permute(2, 3, 0, 4, 1, 5).contiguous().view(b, c, 2 * h, 2 * w)


def _ben_cbr(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1), nn.InstanceNorm2d(out_dim), nn.GELU())


class _PositionEmbeddingSine:
    def __init__(self, num_pos_feats: int = 64, temperature: float = 10000.0, normalize: bool = True):
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2.0 * math.pi

    def __call__(self, b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        not_mask = torch.ones((b, h, w), dtype=torch.float32, device=device)
        y_embed = not_mask.cumsum(dim=1)
        x_embed = not_mask.cumsum(dim=2)
        if self.normalize:
            y_embed = (y_embed - 0.5) / (y_embed[:, -1:, :] + 1e-6) * self.scale
            x_embed = (x_embed - 0.5) / (x_embed[:, :, -1:] + 1e-6) * self.scale
        dim_t = torch.arange(0, self.num_pos_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2).to(dtype=dtype)


class _MCLM(nn.Module):
    def __init__(self, d_model: int, num_heads: int, pool_ratios=(1, 4, 8)):
        super().__init__()
        self.attention = nn.ModuleList([nn.MultiheadAttention(d_model, num_heads, dropout=0.1) for _ in range(5)])
        self.linear1 = nn.Linear(d_model, d_model * 2)
        self.linear2 = nn.Linear(d_model * 2, d_model)
        self.linear3 = nn.Linear(d_model, d_model * 2)
        self.linear4 = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.pool_ratios = pool_ratios
        self.pos = _PositionEmbeddingSine(num_pos_feats=d_model // 2, normalize=True)

    def forward(self, loc: torch.Tensor, glb: torch.Tensor) -> torch.Tensor:
        _, c, h, w = loc.size()
        concated = _ben_patches2img(loc)
        pools, p_poses = [], []
        for pr in self.pool_ratios:
            tgt = (round(h / pr), round(w / pr))
            pool = F.adaptive_avg_pool2d(concated, tgt)
            pools.append(pool.flatten(2).permute(2, 0, 1).contiguous())
            pe = self.pos(pool.shape[0], pool.shape[2], pool.shape[3], loc.device, loc.dtype)
            p_poses.append(pe.flatten(2).permute(2, 0, 1).contiguous())
        pools_t = torch.cat(pools, dim=0)
        p_pos_t = torch.cat(p_poses, dim=0)
        g_pos = self.pos(glb.shape[0], glb.shape[2], glb.shape[3], loc.device, loc.dtype).flatten(2).permute(2, 0, 1).contiguous()

        g_seq = glb.flatten(2).permute(2, 0, 1).contiguous()
        g_seq = self.norm1(g_seq + self.dropout1(self.attention[0](g_seq + g_pos, pools_t + p_pos_t, pools_t)[0]))
        g_seq = self.norm2(g_seq + self.dropout2(self.linear2(self.dropout(F.gelu(self.linear1(g_seq))))))

        l_seq = loc.flatten(2).permute(2, 0, 1).contiguous()
        # '(h w) b c -> h w b c' then '(ng h) (nw w) b c -> (h w) (ng nw b) c'
        g_grid = g_seq.view(h, w, 1, c).view(2, h // 2, 2, w // 2, 1, c)
        # Wait: in upstream BEN2: _g_hw_b_c = view(h, w, b, c) -> (2, h//2, 2, w//2, b, c) -> ((h//2)*(w//2), 4*b, c)
        g_sub = g_grid.permute(1, 3, 0, 2, 4, 5).contiguous().view((h // 2) * (w // 2), 4, c)
        outs = [self.attention[i + 1](lq, gk, gk)[0] for i, (lq, gk) in enumerate(zip(l_seq.chunk(4, dim=1), g_sub.chunk(4, dim=1)))]
        l_seq = self.norm1(l_seq + self.dropout1(torch.cat(outs, dim=1)))
        l_seq = self.norm2(l_seq + self.dropout2(self.linear4(self.dropout(F.gelu(self.linear3(l_seq))))))
        merged = torch.cat((l_seq, g_seq), dim=1)  # (h*w, 5, c)
        return merged.permute(1, 2, 0).contiguous().view(5, c, h, w)


class _MCRM(nn.Module):
    def __init__(self, d_model: int, num_heads: int, pool_ratios=(2, 4, 8)):
        super().__init__()
        self.attention = nn.ModuleList([nn.MultiheadAttention(d_model, num_heads, dropout=0.1) for _ in range(4)])
        self.linear3 = nn.Linear(d_model, d_model * 2)
        self.linear4 = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.sal_conv = nn.Conv2d(d_model, 1, 1)
        self.pool_ratios = pool_ratios

    def forward(self, x: torch.Tensor):
        _, c, h, w = x.size()
        loc, glb = x.split([4, 1], dim=0)
        patched_glb = _ben_img2patches(glb)
        att_map = torch.sigmoid(self.sal_conv(glb))
        att_up = F.interpolate(att_map, size=(2 * h, 2 * w), mode="nearest")
        loc = loc * _ben_img2patches(att_up)

        pools = []
        for pr in self.pool_ratios:
            tgt = (max(1, round((h // 2) / pr)), max(1, round((w // 2) / pr)))
            # Note: patched_glb has spatial size (h//2, w//2); in BEN2 MCRM `b, c, h, w = x.size()`, `tgt_hw = (round(h / pool_ratio), round(w / pool_ratio))`
            tgt = (max(1, round(h / pr)), max(1, round(w / pr)))
            pool = F.adaptive_avg_pool2d(patched_glb, tgt)
            pools.append(pool.flatten(2))  # (4, c, th*tw)
        pools_t = torch.cat(pools, dim=2).permute(0, 2, 1).unsqueeze(2).contiguous()  # (4, nphw, 1, c)
        loc_q = loc.flatten(2).permute(0, 2, 1).unsqueeze(2).contiguous()  # (4, h*w, 1, c)

        outs = [self.attention[i](q, pools_t[i], pools_t[i])[0] for i, q in enumerate(loc_q.unbind(dim=0))]
        out_cat = torch.cat(outs, dim=1)  # (h*w, 4, c)
        src = self.norm1(loc.view(4, c, -1).permute(2, 0, 1) + self.dropout1(out_cat))
        src = self.norm2(src + self.dropout2(self.linear4(self.dropout(F.gelu(self.linear3(src))))))
        src = src.permute(1, 2, 0).contiguous().view(4, c, h, w)
        glb = glb + F.interpolate(_ben_patches2img(src), size=glb.shape[-2:], mode="nearest")
        return torch.cat((src, glb), dim=0), att_up


class BEN2Model(nn.Module):
    def __init__(self):
        super().__init__()
        emb = 128
        self.backbone = SwinBackbone(128, (2, 2, 18, 2), (4, 8, 16, 32), window_size=12, include_stem=True)
        self.sideout5 = nn.Sequential(nn.Conv2d(emb, 1, kernel_size=3, padding=1))
        self.sideout4 = nn.Sequential(nn.Conv2d(emb, 1, kernel_size=3, padding=1))
        self.sideout3 = nn.Sequential(nn.Conv2d(emb, 1, kernel_size=3, padding=1))
        self.sideout2 = nn.Sequential(nn.Conv2d(emb, 1, kernel_size=3, padding=1))
        self.sideout1 = nn.Sequential(nn.Conv2d(emb, 1, kernel_size=3, padding=1))

        self.output5 = _ben_cbr(1024, emb)
        self.output4 = _ben_cbr(512, emb)
        self.output3 = _ben_cbr(256, emb)
        self.output2 = _ben_cbr(128, emb)
        self.output1 = _ben_cbr(128, emb)

        self.multifieldcrossatt = _MCLM(emb, 1, (1, 4, 8))
        self.conv1 = _ben_cbr(emb, emb)
        self.conv2 = _ben_cbr(emb, emb)
        self.conv3 = _ben_cbr(emb, emb)
        self.conv4 = _ben_cbr(emb, emb)
        self.dec_blk1 = _MCRM(emb, 1, (2, 4, 8))
        self.dec_blk2 = _MCRM(emb, 1, (2, 4, 8))
        self.dec_blk3 = _MCRM(emb, 1, (2, 4, 8))
        self.dec_blk4 = _MCRM(emb, 1, (2, 4, 8))

        self.insmask_head = nn.Sequential(
            nn.Conv2d(emb, 384, kernel_size=3, padding=1),
            nn.InstanceNorm2d(384),
            nn.GELU(),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.InstanceNorm2d(384),
            nn.GELU(),
            nn.Conv2d(384, emb, kernel_size=3, padding=1),
        )
        self.shallow = nn.Sequential(nn.Conv2d(3, emb, kernel_size=3, padding=1))
        self.upsample1 = _ben_cbr(emb, emb)
        self.upsample2 = _ben_cbr(emb, emb)
        self.output = nn.Sequential(nn.Conv2d(emb, 1, kernel_size=3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow_batch = self.shallow(x)
        glb_batch = F.interpolate(x, scale_factor=0.5, mode="bilinear")
        parts = [torch.cat((_ben_img2patches(x[i : i + 1]), glb_batch[i : i + 1]), dim=0) for i in range(x.size(0))]
        features = self.backbone(torch.cat(parts, dim=0))
        outputs = []
        for i in range(x.size(0)):
            s, e = i * 5, (i + 1) * 5
            e5 = self.output5(features[4][s:e])
            e4 = self.output4(features[3][s:e])
            e3 = self.output3(features[2][s:e])
            e2 = self.output2(features[1][s:e])
            e1 = self.output1(features[0][s:e])
            loc_e5, glb_e5 = e5.split([4, 1], dim=0)
            e5 = self.multifieldcrossatt(loc_e5, glb_e5)
            e4 = self.conv4(self.dec_blk4(e4 + F.interpolate(e5, size=e4.shape[-2:], mode="bilinear"))[0])
            e3 = self.conv3(self.dec_blk3(e3 + F.interpolate(e4, size=e3.shape[-2:], mode="bilinear"))[0])
            e2 = self.conv2(self.dec_blk2(e2 + F.interpolate(e3, size=e2.shape[-2:], mode="bilinear"))[0])
            e1 = self.conv1(self.dec_blk1(e1 + F.interpolate(e2, size=e1.shape[-2:], mode="bilinear"))[0])
            loc_e1, glb_e1 = e1.split([4, 1], dim=0)
            cat1 = _ben_patches2img(loc_e1)
            cat1 = cat1 + F.interpolate(glb_e1, size=cat1.shape[-2:], mode="bilinear")
            fin = self.insmask_head(cat1)
            sh = shallow_batch[i : i + 1]
            fin = fin + F.interpolate(sh, size=fin.shape[-2:], mode="bilinear")
            fin = self.upsample1(F.interpolate(fin, scale_factor=2.0, mode="nearest"))
            fin = F.interpolate(fin + F.interpolate(sh, size=fin.shape[-2:], mode="bilinear"), scale_factor=2.0, mode="nearest")
            fin = self.output(self.upsample2(fin))
            outputs.append(fin.sigmoid())
        return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# Unified loader and predictor
# ---------------------------------------------------------------------------


def _preprocess(rgb_u8: np.ndarray, resolution: int | tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Match ComfyUI `clip_preprocess(..., crop=False)` ImageNet normalisation."""
    t = torch.from_numpy(np.array(rgb_u8, dtype=np.uint8, copy=True)).to(device=device, dtype=torch.float32) / 255.0
    t = t.permute(2, 0, 1).unsqueeze(0)
    size = resolution if isinstance(resolution, tuple) else (resolution, resolution)
    if tuple(t.shape[2:]) != size:
        t = F.interpolate(t, size=size, mode="bicubic", antialias=True)
    t = torch.clip(255.0 * t, 0.0, 255.0).round() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return ((t - mean) / std).to(dtype=dtype)


def load_predictor(engine: str, weights_path: Path, *, device: str = "cuda", resolution: int | None = None, altvisual_lib: Path | None = None,
                   first: tuple[str, Path] | None = None):
    """Build and load one neural cutout engine from `.safetensors` and return `predict_alpha(rgb_u8) -> float32 (H, W)`.

    pixelmatte takes `predict_alpha(rgb_u8, trimap_u8)` too; without a trimap, `first` (engine, weights) makes one.
    """
    dev = torch.device(device)
    on_cuda = dev.type == "cuda"

    if engine == "pixelmatte":
        from pixelmatte import PixelMatte

        solver = PixelMatte(weights_path, dev)
        rough = []

        def predict_pixelmatte(rgb_u8: np.ndarray, guide: np.ndarray | None = None) -> np.ndarray:
            if guide is None:
                if not rough:
                    rough.extend(load_predictor(first[0], first[1], device=device, altvisual_lib=altvisual_lib))
                predict_first, model = rough
                model.to(dev)
                guide = wide_trimap(predict_first(rgb_u8), rgb=rgb_u8)
                model.to("cpu")
                if on_cuda:
                    torch.cuda.empty_cache()
            if not (guide == 128).any():
                return guide.astype(np.float32) / 255.0
            return solver.matte(rgb_u8, guide, short=int(resolution or 1024))

        return predict_pixelmatte, solver

    if engine == "feynobg":
        import sys
        from PIL import Image

        if altvisual_lib and str(altvisual_lib) not in sys.path:
            sys.path.append(str(altvisual_lib))
        from nobg import BiRefNet as NobgBiRefNet, BiRefNetImageProcessor

        folder = str(weights_path.parent if weights_path.is_file() else weights_path)
        processor = BiRefNetImageProcessor.from_pretrained(folder, local_files_only=True)
        model = NobgBiRefNet.from_pretrained(folder, local_files_only=True).to(dev).eval()

        def predict_fey(rgb_u8: np.ndarray) -> np.ndarray:
            pil = Image.fromarray(rgb_u8, "RGB")
            with torch.inference_mode():
                vals = processor(pil, return_tensors="pt")["pixel_values"].to(dev)
                if on_cuda:
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model(pixel_values=vals)
                else:
                    out = model(pixel_values=vals)
                alpha_t = processor.post_process_alpha_matting(out, [pil.size[::-1]])[0]
                if isinstance(alpha_t, torch.Tensor):
                    return torch.clamp(alpha_t.float(), 0.0, 1.0).cpu().numpy().astype(np.float32)
            return np.asarray(alpha_t, dtype=np.float32) / 255.0

        return predict_fey, model

    sd = load_file(str(weights_path), device="cpu")
    if engine == "ben2":
        res = int(resolution or 1024)
        model = BEN2Model()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"BEN2 missing state_dict keys: {missing[:8]}")
        del sd
        model = model.to(device=dev, dtype=torch.float32).eval()

        def predict_ben2(rgb_u8: np.ndarray) -> np.ndarray:
            h, w = rgb_u8.shape[:2]
            with torch.inference_mode():
                inp = _preprocess(rgb_u8, res, dev, torch.float32)
                if on_cuda:
                    with torch.autocast("cuda", dtype=torch.float16):
                        pred = model(inp).float()
                else:
                    pred = model(inp).float()
                up = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                mi, ma = up.min(), up.max()
                if float(ma - mi) > 1e-5:
                    up = (up - mi) / (ma - mi)
                return torch.clamp(up, 0.0, 1.0).cpu().numpy().astype(np.float32)

        return predict_ben2, model

    variant = "swin_l"
    default_res = {"birefnet_matting": 2048, "lucida": 2048, "birefnet_dynamic": 1536}.get(engine, 1024)
    res = int(resolution or default_res)
    model = BiRefNetModel(variant=variant)
    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"{engine} missing state_dict keys: {missing[:8]}")
    del sd
    # Match ComfyUI BackgroundRemovalModel precision (float32 weights, optional autocast or fp32).
    model = model.to(device=dev, dtype=torch.float32).eval()

    use_amp = on_cuda and engine in ("birefnet_matting", "lucida", "birefnet_dynamic")

    def predict_biref(rgb_u8: np.ndarray) -> np.ndarray:
        h, w = rgb_u8.shape[:2]
        with torch.inference_mode():
            size = picture_size(h, w, res) if engine == "birefnet_dynamic" else res
            inp = _preprocess(rgb_u8, size, dev, torch.float32)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(inp).float()
            else:
                logits = model(inp).float()
            up = F.interpolate(logits, size=(h, w), mode="bicubic", antialias=False)
            mask = up.sigmoid()[0, 0]
            return mask.cpu().numpy().astype(np.float32)

    return predict_biref, model
