# trace

Trace raster icon silhouettes and lettering into editable SVG paths with VTracer and render target-scale previews.

Traces raster icons, silhouettes and lettering into editable SVG paths using VTracer (MIT OR Apache-2.0) and ensures an explicit `viewBox`.
Use `clustering: "bw"` with `input_mode: "alpha_mask"` for monochrome icon silhouettes, `input_mode: "luma_white"` for dark lettering, or `clustering: "color-cluster"` for flat multi-color badges.
Rasterizes `vector.svg` to transparent PNGs under `previews/` at every size in `preview_sizes` and composes a light/dark comparison sheet in `preview.png`.
Supply `max_paths` to enforce a pass/fail path complexity gate, and `simplify` or `max_colors` to keep traced vectors compact.
Use `"optical_sizes":[16,{"size":32,"inset":2}]` for registered PNG layers and metrics in optical/. See [optical sizes](../../../../docs/artpipe/kinds/icon.md).
Set `"contours":{"offset_mm":0.4,"dpi":300}` for Manifold polygon processing (requires the optional Manifold library). Supply raster alpha, dark marks on white, or JSON `{"size":[16,16],"paths":[[[1,1],[14,1],[1,14]]]}`. Paths close implicitly. Use opposite winding for holes with nonzero fill. Coordinates start at top left.
Contour mode uses threshold, input_mode, simplify (px before offset), fill_color, preview_sizes and max_paths. VTracer settings do not apply. Positive offsets add canvas padding. stroke_px converts closed boundaries to filled bands. Reuse contours.json, check input contacts, changed area in px², ring counts and proof IoU in trace.json.

## Example brief

```json
{"goal": "trace", "input": "$icon", "clustering": "color-cluster", "mode": "spline", "preview_sizes": [32, 64, 128, 256]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe trace --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` or `contours` | Required | Input raster image (icon silhouette, lettering, badge or flat graphic) or polygon JSON (requires contours). |
| `optical_inputs` | list of `image` | Optional | Ordered foreground overrides, backgrounds or masks (requires nonempty optical_sizes). |
| `clustering` | `str` · `"color-cluster"`, `"bw"`, `"watershed"` | `"color-cluster"` | VTracer region clustering mode. |
| `hierarchical` | `str` · `"stacked"`, `"cutout"` | `"stacked"` | Path stacking mode: stacked layers or non-overlapping cutout mosaic. |
| `mode` | `str` · `"spline"`, `"polygon"`, `"pixel"` | `"spline"` | Curve-fitting mode for traced paths. |
| `input_mode` | `str` · `"rgba"`, `"alpha_mask"`, `"luma_white"` | `"rgba"` | Input preparation: rgba (direct or white-backed for bw), alpha_mask (alpha silhouette; requires clustering=bw unless contours is set) or luma_white. |
| `filter_speckle` | `int` · 0 to 128 | `4` | Discard patches smaller than this pixel count. |
| `color_precision` | `int` · 1 to 8 | `6` | Significant bits per RGB channel in color clustering. |
| `gradient_step` | `int` · 0 to 255 | `16` | Color difference threshold between gradient layers. |
| `simplify` | `num` · 0 to 64 | `null` | Optional curve simplification tolerance in pixels. |
| `path_precision` | `int` · 0 to 8 | `2` | Decimal places in SVG path coordinates. |
| `max_colors` | `int` · 2 to 256 | `null` | Optional automatic color quantization cap. |
| `optimize` | `int` · 0 to 2 | `2` | VTracer SVG optimization level (0=off, 1=cleanup, 2=shorthands). |
| `threshold` | `int` · 0 to 255 | `128` | Threshold used by bw clustering and alpha_mask input mode. |
| `fill_color` | `str` | `null` | Optional #RRGGBB fill override (requires clustering=bw unless contours is set). |
| `preview_sizes` | `list` | `[32, 64, 128, 256]` | Nonempty list of unique integer pixel box sizes in 8..2048 for SVG raster previews. |
| `max_paths` | `int` · at least 1 | `null` | Optional gate: fail when traced SVG path count exceeds this limit. |
| `optical_sizes` | `list` | `null` | Nonempty list of unique square pixel sizes in 4..2048 or {size,inset?,offset?:[x,y],foreground?,background?,mask?}. Layer numbers index optical_inputs from 1. |
| `contours` | `object` | `null` | Closed silhouette operations with offset_px or offset_mm+dpi (dpi > 0, not both), stroke_px (>= 0) and fill_rule (nonzero or evenodd). Writes contours.json. |

## Outputs

Primary file `vector.svg` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `vector.svg` | `svg` | Yes |
| `trace.json` | `trace` | Yes |
| `previews` | `directory` | Yes |
| `preview.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `valid_svg` | Structural |
| `previews_rendered` | Structural |
| `path_count` | <= `max_paths` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |
| Commands |  |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 4 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect editable paths in vector.svg and check silhouette fidelity, curve corners and small-size legibility in preview.png.

Use `./art describe trace --full` for integrity overrides.

## Results

- 5/7 showcase examples marked `works` and 2 marked `limitation` on 2026-12-16 (`output/showcase/trace/showcase.json`).
- “The offset keeps the counters in the master, but one opening closes at 16 px.” (`output/showcase/trace/showcase.json`, `edgenorth`)
- “A six-pixel band follows both boundaries of the hollow rectangle. The circular mask cuts the outer corners.” (`output/showcase/trace/showcase.json`, `edgering`)
- “Use the full vector for the square frame.” (`output/showcase/trace/showcase.json`, `edgering`)

## Known issues

- “The lettering needs more room at the smallest size.” (`output/showcase/trace/showcase.json`, `edgenorth`)
