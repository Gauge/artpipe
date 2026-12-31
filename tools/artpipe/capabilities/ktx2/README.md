# ktx2

Encode a texture or sprite atlas to Khronos KTX2 with Basis Universal (ETC1S or UASTC).

Uses pinned KTX-Software (Apache-2.0) to encode PNG or raster textures into KTX2 with Basis Universal ETC1S (basis-lz) or UASTC (+ Zstd) and verifies the output with ktx validate and header checks.

Set `verify_mips` to inspect decoded/0.png and every smaller level in order. ktx2.json includes stored payload bytes, normalized channel MAE and alpha coverage at 0.5 or angular error in degrees for reconstructed positive-Z normals. Uses the same uncompressed KTX filter chain and RGBA8 CPU transcode. Device block formats can differ.

To pack independent 8-bit images before encoding, name input src0 and the entries of sources src1 onward. For example, `"pack":["src0.r","!src1.g","src2.b",1]` copies two channels, inverts green and sets opaque alpha. Set color_space to linear for data. packed.png records the exact encoder input.

## Example brief

```json
{"goal": "ktx2", "input": "$image", "codec": "etc1s"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe ktx2 --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Source raster texture or atlas image. |
| `sources` | list of `image` | Optional | Additional images src1, src2, … after input (src0). Requires pack. |
| `codec` | `str` · `"etc1s"`, `"uastc"` | `"etc1s"` | Basis Universal mode: etc1s (smaller, BasisLZ) or uastc (higher fidelity, optional Zstd). |
| `color_space` | `str` · `"srgb"`, `"linear"` | `"srgb"` | Color transfer function: srgb for color/albedo, linear for normals/data maps. |
| `mipmaps` | `bool` | `false` | Generate full mipmap chain during encoding. |
| `zstd` | `int` · 0 to 22 | `9` | Zstandard supercompression level for UASTC (0 disables; ignored for ETC1S). |
| `clevel` | `int` · 0 to 6 | `1` | ETC1S compression effort level (0..6). |
| `qlevel` | `int` · 1 to 255 | `128` | ETC1S quality level (1..255). |
| `uastc_quality` | `int` · 0 to 4 | `1` | UASTC encoding effort level (0..4). |
| `uastc_rdo` | `bool` | `false` | Enable UASTC rate-distortion optimization for smaller Zstd files. |
| `uastc_rdo_l` | `num` · 0.001 to 10.0 | `1.0` | UASTC RDO lambda scalar when uastc_rdo is true. |
| `normal_mode` | `bool` | `false` | Encode tangent-space normal maps as two-channel X+Y (requires color_space linear; cannot be combined with premultiply_alpha). |
| `premultiply_alpha` | `bool` | `false` | Premultiply straight RGB by alpha prior to Basis Universal block encoding (cannot be combined with normal_mode). |
| `verify_mips` | `bool` | `false` | Decode each stored level to PNG and compare to the uncompressed chain. |
| `pack` | `list` | `null` | Three or four entries copying RGB or RGBA bytes from src0..srcN, with ! inversion or constants 0..1. |

## Outputs

Primary file `texture.ktx2` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `texture.ktx2` | `ktx2` | Yes |
| `ktx2.json` | `ktx2info` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `ktx_valid` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |
| Commands | `ktx` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 8 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect transcoded GPU texture quality on target hardware, especially alpha fringes, gradients and fine sprite edges.

Use `./art describe ktx2 --full` for integrity overrides.

## Results

- 6/6 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/ktx2/showcase.json`).
