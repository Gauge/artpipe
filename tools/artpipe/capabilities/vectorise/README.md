# vectorise

Convert raster artwork into silhouette, layered (N-colour) or lineart SVGs with target-scale previews and vector geometry facts.

Flat artwork and hard-edged pixel art are the best candidates. Fine engraved lines and photographic textures can become broken or misleading shapes.

Unified CPU vectorisation block supporting three modes:
- `layered`: quantises or locks foreground pixels to `colors` (or an explicit `palette`) in Oklab (`recolour`), unmixes anti-aliased boundary pixels (`defringe_aa=true`) so AA transitions do not spawn extra fringe shapes, absorbs 8-connected speckles smaller than `min_area`, and traces `stacked` (gap-free overlapping) or `cutout` (disjoint mosaic) SVG layers.
- `silhouette`: extracts monochrome closed foreground paths from alpha or luminance (`input_source`, `threshold`, `adaptive`), or performs exact Manifold boolean polygon offsets and stroke bands when `contours` is set. Without transparency it takes only what is dark (`luma`) or bright (`luma_inv`): cut a thing out of its picture first.
- `lineart`: extracts dark ink strokes from transparent or paper-backed line art (`paper`, `threshold`, `adaptive=true`), preserving thin strokes and enclosed letter counters.

Outputs `out.svg` with native `viewBox="0 0 W H"`, rasterises target-scale PNGs under `previews/` via pinned `resvg-py` (0.5.0 / `resvg` 0.48.1), composes a dark/light checkerboard comparison sheet in `preview.png` via `compose` and `transform`, and writes `vector.json` with path/node/hole/colour counts, rasterised per-colour IoU, shared-edge gap counts and input gradient/suitability facts (`gradient_status: "none" | "banded" | "unsupported"`).

## Example brief

```json
{"goal": "vectorise", "input": "$icon", "mode": "layered", "colors": 6, "layering": "stacked", "curve_mode": "spline", "preview_sizes": [32, 64, 128, 256]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe vectorise --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` or `contours` | Required | Input raster image (icon, logo with lettering, line-art page, flat character, pixel sprite or cel graphic) or polygon JSON when contours is set. |
| `optical_inputs` | list of `image` | Optional | Optional ordered foreground overrides, backgrounds or masks for optical_sizes export (requires nonempty optical_sizes). |
| `mode` | `str` · `"layered"`, `"silhouette"`, `"lineart"` | `"layered"` | Vectorisation mode: layered (N colours or explicit palette), silhouette (monochrome foreground) or lineart (ink strokes). |
| `colors` | `int` · 1 to 256 | `null` | Target colour count N for layered mode (without it and palette, 8 to 32, as many as keep the picture's colours; must be 1 or omitted in silhouette/lineart; cannot be combined with palette). |
| `palette` | `list` | `null` | Explicit list of 1..256 #RRGGBB target swatches for layered mode only (cannot be combined with colors). |
| `space` | `str` · `"oklab"`, `"lab"`, `"srgb"` | `"oklab"` | Perceptual colour space for palette fitting and locking in layered mode. |
| `smoothing` | `num` · 0 to 64 | `null` | Curve fit tolerance in native pixels. Default 0.35, capped at 0.08 x the typical stroke or region width so thin strokes keep their shape; vector.json records the value used and the node count it produced. |
| `corner_threshold` | `num` · 0 to 180 | `null` | Interior corner angle in degrees (0..180): anchors at or below it stay sharp joints (default 135). |
| `min_area` | `int` · 0 to 4096 | `null` | Minimum 8-connected shape or enclosed counter area in pixels (defaults to 4 for layered/silhouette, 2 for lineart). |
| `layering` | `str` · `"stacked"`, `"cutout"` | `"stacked"` | Layer topology: stacked back-to-front overlapping fills (0 shared-edge gaps) or non-overlapping cutout mosaic. |
| `curve_mode` | `str` · `"spline"`, `"polygon"`, `"pixel"` | `"spline"` | Path geometry fitting mode: cubic Bezier spline, polygon lines or exact pixel-grid edges. |
| `subpixel` | `int` · 1 to 4 | `null` | Subpixel contour sampling scale factor (1..4) before curve fitting, rescaled back to native viewBox. |
| `input_source` | `str` · `"auto"`, `"alpha"`, `"luma"`, `"luma_inv"` | `"auto"` | Foreground extraction channel for silhouette and lineart modes. |
| `threshold` | `int` · 1 to 255 | `128` | Alpha or luminance binarisation threshold (1..255). |
| `adaptive` | `bool` | `false` | Use local Bradley-Roth integral-image adaptive thresholding for uneven-paper line art. |
| `adaptive_window` | `int` · 3 to 255 | `31` | Local mean window diameter in pixels when adaptive=true. |
| `defringe` | `bool` | `true` | Strip background matte colour fringe from semi-transparent boundary pixels in Oklab. |
| `defringe_aa` | `bool` | `true` | Unmix 1-2 px anti-aliased linear-blend pixels at sharp interior region edges so AA ramps do not trace as extra shapes. |
| `denoise` | `int` · 0 to 9 | `0` | Optional edge-preserving bilateral filter diameter (0=off, 3..9 px) before palette fitting. |
| `fill_color` | `str` | `null` | Optional #RRGGBB fill override for silhouette, lineart or contours mode (rejected in plain layered mode). |
| `paper` | `list` | `null` | Optional [R, G, B] integer byte triplet (0..255) for opaque lineart extraction (defaults to [255, 255, 255]). |
| `path_precision` | `int` · 0 to 8 | `2` | Decimal places in SVG path coordinates. |
| `preview_sizes` | `list` | `[32, 64, 128, 256]` | Unique integer pixel sizes in 8..2048 for rasterised SVG previews (empty list falls back to [32, 64, 128, 256]). |
| `optical_sizes` | `list` | `null` | Optional nonempty list of unique square pixel sizes in 4..2048 or {size,inset?,offset?:[x,y],foreground?,background?,mask?} specs for optical/ export. |
| `contours` | `object` | `null` | Optional Manifold boolean contour processing {offset_px\|offset_mm+dpi (dpi > 0), stroke_px? (>=0), fill_rule? (nonzero\|evenodd)} in silhouette mode. Writes contours.json. |
| `max_paths` | `int` · at least 1 | `null` | Optional gate: fail when SVG path count exceeds this limit. |
| `max_nodes` | `int` · at least 1 | `null` | Optional gate: fail when total SVG anchor node count exceeds this limit. |

## Outputs

Primary file `out.svg` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `out.svg` | `svg` | Yes |
| `preview.png` | `image` | Yes |
| `previews` | `directory` | Yes |
| `vector.json` | `metadata` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `valid_svg` | Structural |
| `previews_rendered` | Structural |
| `path_count` | <= `max_paths` |
| `node_count` | <= `max_nodes` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 4 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect editable paths, corners, letter counters and shared boundaries in out.svg, and verify target-scale legibility on dark and light checkerboards in preview.png.

Use `./art describe vectorise --full` for integrity overrides.
