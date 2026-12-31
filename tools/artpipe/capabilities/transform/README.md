# transform

Crop, pad, scale, rotate, flip, fit to a canvas, snap to a pixel grid or wrap a tile, with the matrix recorded (CPU, exact).

Run `./art make transform '{"input":"in.png","ops":[...]}'`. Ops run in order on one image; an optional `mask` follows them and is written as `mask.png`. `transform.json` records the input and output facts (size, mode, bit depth, palette, alpha, ICC, EXIF), every op with its matrix, resampler and notes, the total `matrix` and `inverse` (3x3, input to output, continuous coordinates: pixel (i, j) covers [i, i+1) x [j, j+1)), `lossless`, mapped `points` and `boxes`, and seam metrics after a wrap.

Ops:
- `crop`: `box` [x0, y0, x1, y1] (may pass the edges; outside takes `fill`), or `to: content` (alpha, or mask when given, above `threshold`) with `margin` (px or [l, t, r, b]) or `context` (fraction of the larger side), `min_size`, `square`, `clamp` (shift inside the image).
- `pad`: `left`, `top`, `right`, `bottom`, or `to` [w, h] with `align` [x, y] (0.5 centres; leftover pixels go right and down). `fill`: transparent, #rrggbb(aa), channel values, edge, reflect, wrap, border_median or border_mode.
- `scale`: `factor`, `size`, `width` and/or `height`; `filter` (or `resample`) nearest, box, bilinear, hamming, bicubic or lanczos. Integer nearest factors copy pixels exactly (pixel art).
- `rotate`: `degrees` counterclockwise, `expand`, `center`; quarter turns with expand (or square images) are exact. `affine`: `matrix` [[a, b, c], [d, e, f]] and `size`. Filters nearest, bilinear, bicubic or lanczos4.
- `flip`: `axis` x (mirror) or y.
- `fit`: place the content on a `canvas` [w, h]: `content` alpha, mask, image or a box; `mode` contain, cover, height, width or none, or `scale`, `size`, `height`, `width`; `region`, `margin`, `max_size`, `upscale`; `align`, or `axis` (center, mass or an x) at `at_x`; `ground` puts the content bottom on that line; `clamp` keeps it that many pixels inside (null disables); `cell` keeps whole-number factors on a pixel grid; `background`, `composite` over or replace.
- `grid`: snap to a pixel grid: `cell` detect, px or [w, h], or `size` (cells of the longer side, or [columns, rows]), `offset`; one colour per cell (`sampler` mode or median), binary alpha at `alpha_threshold`, optional `defringe`, `upscale` by an integer. Detection finds integer steps and non-integer steps of resampled grids (0.8x-1.5x measured) and Gaussian blur up to about 0.15 cell; heavier blur gives `detected: false` (no grid invented). 16-bit input is snapped on its 8-bit values (noted).
- `wrap`: `mode` periodic (make the tile seamless; colour changes, alpha kept) or shift with `shift` [dx, dy] (exact roll). Periodic runs only when the seam rule finds a seam (`when: seam`, as the tile kind; `when: always` forces it); an already seamless tile is returned unchanged (`already_seamless`). The fix makes opposing edges equal, so a content mismatch across the seam moves one pixel in: `seam_band` gives, per axis, the largest of the wrap step and the steps one pixel in over the seam rule allowance (max of 1.35 x mean step, 1.15 x 95th-percentile step, 2 levels); `needs_repaint` (ratio > 1) marks inputs that need a repaint pass of the band: typically scenes, photos and objects cut by the frame; textures and already periodic tiles rarely.
- `trim_alpha`: clear faint alpha more than `reach` px outside the `core` (>= level) figure.

Resampling ops blend in premultiplied alpha (`alpha: straight` opts out) and sRGB-encoded values (`space: linear` for linear light). 8-bit sRGB resampling uses Pillow's 8-bit kernels; 16-bit, linear and `precision: float` use float32. Output keeps the input mode and bit depth; palette images stay indexed unless an op blends colours (then RGBA, noted).

## Example brief

```json
{"goal": "transform", "input": "$image", "ops": [{"op": "crop", "to": "content", "margin": 4}, {"op": "fit", "canvas": [256, 256], "margin": 8}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe transform --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `mask` | `image` | Optional | Optional element or mask (same size); it follows every op and is written as mask.png. Required when fit uses content=mask; crop can also use it as content. |
| `ops` | `list` | Required | Nonempty list of ordered operations, each {"op": crop\|pad\|scale\|rotate\|flip\|affine\|fit\|grid\|wrap\|trim_alpha, ...}. See the guide for fields. wrap periodic leaves an already seamless tile unchanged and makes opposing edges equal otherwise; content that differs across opposite edges (scenes, photos, objects or strokes cut by the frame, strong one-way gradients) then shows one pixel in: transform.json seam_band.needs_repaint (band step over the seam rule allowance > 1) marks inputs that need a repaint pass of the seam band. grid cell detect finds integer and non-integer steps (resampled grids) and Gaussian blur up to about 0.15 cell; heavier blur reports detected false rather than a wrong grid. |
| `points` | `list` | `null` | Optional [x, y] points in continuous input coordinates (pixel centres at +0.5) to map through the ops. |
| `boxes` | `list` | `null` | Optional [x0, y0, x1, y1] boxes to map (axis-aligned bounds of the result). |
| `exif` | `str` · `"apply"`, `"ignore"` | `"apply"` | Apply the EXIF orientation tag before the ops, or ignore it. |

## Outputs

Primary file `transformed.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `transformed.png` | `image` | Yes |
| `transform.json` | `transform` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check transform.json notes, output size and lossless; inspect edges at target size when resampling.

Use `./art describe transform --full` for integrity overrides.
