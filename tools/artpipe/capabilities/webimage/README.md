# webimage

Encode raster images or sprite sheets to lossless WebP and optional AVIF via Pillow.

Exports lossless WebP (default, exact RGB under alpha) and/or optional AVIF using Pillow, verifying each encoded file decodes cleanly with matching dimensions and alpha.

Alternatively supply derivatives, e.g. [{"name":"wide","size":[960,400],"fit":"crop","protect":[[40,30,95,80]],"format":"jpeg","matte":"#ffffff","max_bytes":70000}]. Each optional rect and protect box is [x,y,width,height] in original pixels. Crop centres on the selected rectangle then shifts to retain protected boxes where possible. Pad fits inside the canvas. Matte flattens alpha and fills padding. JPEG requires matte. Formats are png (default), jpeg or webp. The report lists clipped box indices and budget misses. Lossy JPEG or WebP searches down from quality. Impossible budgets keep the smallest tested file for inspection.

For a naturally ordered PNG directory set animation, e.g. {"format":"apng","durations_ms":[80,120],"alpha":"straight","color":"srgb","loop":0}. Supply one duration to repeat or one per frame. Supply sRGB pixels. A profile is embedded for APNG and WebP. GIF assumes sRGB, needs 10 ms multiples and binary alpha. Use alpha "opaque" with matte "#rrggbb" to flatten. Loop 0 repeats indefinitely. Compare decoded timing, alpha error, endpoint difference and bytes in webimage.json. Derivatives and animation each replace the original formats export. When either is present, `formats` must be omitted or exactly `['webp']`; other format lists are rejected, and derivatives and animation are mutually exclusive. Animation requires at least two PNGs with matching dimensions. Ordinary exports produce bundle-eligible `image.webp` and/or `image.avif`; derivatives produce bundle-eligible `derivatives/<name>.<format>`; animation produces bundle-eligible `animation.png` for APNG, otherwise `animation.webp` or `animation.gif`. The `webimage.json` report is not bundle-eligible.

## Example brief

```json
{"goal": "webimage", "input": "$image", "formats": ["webp"]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe webimage --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` or `directory` | Required | Source raster image or sprite atlas. |
| `formats` | `list` | `["webp"]` | Non-empty, unique list of target formats from ['webp', 'avif']. |
| `lossless` | `bool` | `true` | Encode WebP losslessly with exact RGB preservation under alpha (default true). |
| `quality` | `int` · 1 to 100 | `80` | Quality setting for lossy WebP and AVIF (1..100, default 80). |
| `avif_lossless` | `bool` | `false` | Encode AVIF at quality 100 with 4:4:4 chroma subsampling (reduces YUV error). |
| `method` | `int` · 0 to 6 | `4` | WebP encoder compression effort (0..6, default 4). |
| `speed` | `int` · 0 to 10 | `6` | AVIF encoder speed (0 slowest/smallest .. 10 fastest, default 6). |
| `derivatives` | `list` | `null` | Exact named outputs with source rect, protected boxes, fit, matte, format and optional byte cap. |
| `animation` | `object` | `null` | Encode a PNG directory with explicit frame durations, alpha and sRGB colour. |

## Outputs

Primary file `webimage.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `webimage.json` | `webimageinfo` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `decoded_ok` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 4 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect alpha edges, fine pixel art and subtle gradients; use lossless WebP for pixel-exact delivery and verify AVIF chroma fidelity.

Use `./art describe webimage --full` for integrity overrides.

## Results

- 7/9 showcase examples marked `works` and 2 marked `limitation` on 2026-12-16 (`output/showcase/webimage/showcase.json`).
- “The GIF keeps a transparent border. Its palette turns the sky gradient into visible bands.” (`output/showcase/webimage/showcase.json`, `delivery26fjordloop`)
- “The four frames use sRGB. GIF uses binary transparency.” (`output/showcase/webimage/showcase.json`, `delivery26fjordloop`)

## Known issues

- “The wide strip cannot include both protected corners. The report identifies each clipped box.” (`output/showcase/webimage/showcase.json`, `delivery26fjord`)
