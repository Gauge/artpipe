# uikit

Export interactive HUD widget states, nine-slice metadata, packed state atlas and scaled label-box previews.

Set layout_only for panel.png and uikit.json with nine pixel rectangles and normalized UVs. By default, synthesizes normal, hover, pressed, focus and disabled widget states from a base raster while preserving nine-slice borders.
Packs all state images into `atlas.png` and `atlas.json` via `atlaspack` with edge extrusion when `padding` is positive, and writes individual PNGs under `states/`. The page grows past 2048 px where the states need it, and a note says so.
Wraps labels inside the padded nine-slice center at each scale. If wrapping needs more room, the preview tries a smaller font down to 10 logical pixels or the requested size if smaller. An unfit label is omitted from the preview, kept in the metadata, and reported with the panel name.
Other fonts fill in for characters the preview font lacks. Arabic shaping requires Pillow's RAQM layout; without it, a warning says Arabic is neither joined nor drawn right to left. A warning names characters no font here has; the preview shows their codes.
Supply `max_overflow_ratio` (e.g. `1.0`) to enforce a pass/fail gate when fitted text still exceeds any label box; it cannot be combined with `layout_only`; use `resample: "nearest"` for pixel-art HUD widgets.
Use `"optical_sizes":[16,{"size":32,"inset":2}]` for registered PNG layers and metrics in optical/. See [optical sizes](../../../../docs/artpipe/VISUAL.md).

## Example brief

```json
{"goal": "uikit", "input": "$panel", "margins": [12, 12, 12, 12], "label": "Confirm"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe uikit --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Base normal-state UI widget raster (PNG preferred for alpha). |
| `optical_inputs` | list of `image` | Optional | Ordered foreground overrides, backgrounds or masks; nonempty optical_inputs require a nonempty optical_sizes list. |
| `margins` | `list` | Required | Nine-slice margins [left, top, right, bottom] in nonnegative integer pixels; they must leave a positive center in the base image. |
| `states` | `list` | `["normal", "hover", "pressed", "focus", "disabled"]` | Nonempty unique subset of normal, hover, pressed, focus, disabled. |
| `scales` | `list` | `[1, 2]` | Nonempty finite UI scale factors in (0, 16], evaluated for stretched boxes and labels. |
| `sizes` | `list` | `null` | Optional nonempty logical target [[width, height], ...] boxes; each dimension is an integer in 4..4096. Defaults to base size and a second box at least twice as wide (width max(2*width, width+64)). |
| `label` | `str` | `null` | Optional text wrapped and fitted inside each nine-slice label box. |
| `label_padding` | `list` | `[0, 0, 0, 0]` | Four nonnegative integer pixels [left, top, right, bottom] of extra label inset inside the nine-slice center box. |
| `font_size` | `int` · 6 to 256 | `16` | Logical label size before scale. Fit can shrink to 10 logical pixels or the requested size if smaller. |
| `focus_color` | `str` | `"#4DA3FF"` | Hex color as #RRGGBB or #RRGGBBAA for the focus state outline. |
| `focus_width` | `int` · 1 to 32 | `2` | Focus outline thickness in pixels. |
| `resample` | `str` · `"lanczos"`, `"nearest"` | `"lanczos"` | Resampling filter for scaled nine-slice previews. |
| `padding` | `int` · 0 to 64 | `2` | Atlas edge-extrusion gutter in pixels; 0 disables edge extrusion. |
| `max_overflow_ratio` | `num` · at least 0 | `null` | Optional gate: fail when max(label_w/box_w, label_h/box_h) exceeds this ratio. |
| `layout_only` | `bool` | `false` | Write the panel and nine-slice metadata without widget states; cannot be combined with max_overflow_ratio. |
| `optical_sizes` | `list` | `null` | Nonempty list of unique square sizes in 4..2048 or {size,inset?,offset?:[x,y],foreground?,background?,mask?}; inset must be nonnegative with 2*inset < size, offsets must be two integer shifts with absolute value smaller than size, and layer numbers index optical_inputs from 1. |

## Outputs

Primary file `uikit.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `uikit.json` | `uikit` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `states_complete` | Structural |
| `valid_label_boxes` | Structural |
| `overflow_ratio` | <= `max_overflow_ratio` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 4 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect state contrast, nine-slice corner preservation, focus ring clarity and label fit in preview.png at target scales.

Use `./art describe uikit --full` for integrity overrides.

## Results

- 6/7 showcase examples marked `works` and 1 marked `limitation` on 2026-12-16 (`output/showcase/uikit/showcase.json`).
- “The circular mask takes a sliver off the ears at both framed sizes.” (`output/showcase/uikit/showcase.json`, `boxbear`)
- “The layer files keep those edges available for repositioning.” (`output/showcase/uikit/showcase.json`, `boxbear`)
