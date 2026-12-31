# compose

Stack layers with masks, positions, z-order, groups, blend modes and protected pixels into composite.png, layers.ora and layout.json (CPU, exact).

Run `./art make compose '{"layers":[{"image":"bg.png"},{"image":"fg.png","x":16,"y":24,"z":1,"blend":"multiply","opacity":0.85}]}'`. Layers sort stably back-to-front by `(z, index)` and composite in float64 W3C Compositing and Blending Level 1 arithmetic. Consecutive layers sharing `group` / `groups` form isolated OpenRaster `<stack isolation="isolate">` groups. Writes `composite.png`, `layers.ora` (OpenRaster 0.0.3 with reversible `urn:artpipe:layers:1` layer masks) and `layout.json`. The default `shadowproxy/contact_shadow.png` is a 256 × 256 sprite. Scale it to the footprint with the layer’s `ops` (for example, `[{"op":"scale","size":[220,44]}]`), then position the scaled sprite at the feet using `x` and `y` below the cutout. See `workflows/artpipe/flat-shadow.json`.

Options:
- `blend`: `normal` (`svg:src-over`), `multiply`, `screen`, `overlay`, `add` (`svg:plus`), `darken`, `lighten`, `color_dodge`, `color_burn`, `hard_light`, `soft_light`, `difference`, `exclusion`.
- `space`: `srgb` (gamma-encoded, matching 2D editors) or `linear` (IEC 61966-2-1 linear light via `checks.colour`).
- `alpha` / `output_alpha`: `straight` or `premultiplied` (`alpha` is settable stack-wide or per layer; `output_alpha` is stack-wide).
- `protect`: canvas-level or per-layer protection mask; full-strength protected pixels stay byte-identical to `base` / backdrop.
- `ops`: optional per-layer `transform` op list (scale, pad, crop, fit) applied to the layer and its mask before placement.
- `resplit`: writes each layer's visible contribution and occlusion-adjusted visible mask under `contributions/`.

## Example brief

```json
{"goal": "compose", "layers": [{"image": "$background"}, {"image": "$foreground", "x": 16, "y": 24, "z": 1, "blend": "normal", "opacity": 1.0}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe compose --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `ora` or `layout` or `json` | Optional | Optional .ora archive or layout.json to unpack, re-compose or re-split. |
| `base` | `image` | Optional | Optional base canvas image beneath all layers (and reference for protected pixels). |
| `protect` | `image` | Optional | Optional canvas-sized grayscale protection mask (white/max stays byte-identical to base/background). |
| `images` | list of `image` | Optional | Optional image list referenced by integer index in layers[].image (or pass paths/@refs directly in layers[].image). |
| `masks` | list of `image` | Optional | Optional mask list referenced by integer index in layers[].mask or layers[].protect. |
| `layers` | `list` | `null` | Layer list [{image, mask?, x?, y?, z?, blend?, opacity?, group?, groups?, protect?, visible?, alpha?, ops?}]; required unless input is given. |
| `size` | `list` | `null` | Canvas [width, height] in pixels (defaults to base size, else first layer size). |
| `background` | `str` | `"transparent"` | Initial canvas fill: 'transparent' or #rrggbb(aa). |
| `space` | `str` · `"srgb"`, `"linear"` | `"srgb"` | Compositing and blending colour space: gamma-encoded sRGB or IEC 61966-2-1 linear light. |
| `alpha` | `str` · `"straight"`, `"premultiplied"` | `"straight"` | Default alpha encoding of input layers (overridable per layer). |
| `output_alpha` | `str` · `"straight"`, `"premultiplied"` | `"straight"` | Output composite.png alpha encoding. |
| `bits` | `str` · `"auto"`, `"8"`, `"16"` | `"auto"` | Output bit depth: auto (16-bit when any input is 16-bit, else 8-bit), 8 or 16. |
| `keep_base_alpha` | `bool` | `false` | Preserve base image alpha channel byte-identically after RGB compositing. |
| `keep_palette` | `bool` | `false` | Keep mode-P indexed palette on composite.png when compositing creates no new colours. |
| `resplit` | `bool` | `false` | Also compute and write each layer's visible contribution and mask under contributions/. |
| `unpack` | `bool` | `false` | When input is an .ora archive, also extract individual layer PNGs under layers/ and write roundtrip.json. |
| `exif` | `str` · `"apply"`, `"ignore"` | `"apply"` | Apply EXIF orientation tags on layer load, or ignore them. |

## Outputs

Primary file `composite.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `composite.png` | `image` | Yes |
| `layers.ora` | `ora` | Yes |
| `layout.json` | `layout` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `protected_unchanged` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 8 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check layer z-order, alpha edges, blend interactions, canvas clipping and protected regions at target resolution.

Use `./art describe compose --full` for integrity overrides.
