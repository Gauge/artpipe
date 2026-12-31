# recolour

Change colours inside an optional mask by perceptual shift, palette mapping, palette lock or painted colour key.

Deterministic CPU colour changes inside an optional mask or protection mask. Every pixel where mask is 0 (or protect is 255) remains byte-identical, and source alpha is preserved unless alpha_threshold binarises sprite alpha in lock or quantise mode.

Modes:
- `shift`: perceptual shift in CIE Lab (`space=lab`, default) or Oklab (`space=oklab`), via Cartesian `shift=[dL,da,db]` or cylindrical `hue`, `chroma`, `chroma_scale` and `lightness`.
- `map`: map to `color` or `palette` (with optional 1-to-1 `source_palette` cluster shift, monochrome `tint` ramp, `match_image`+`match_mask` statistical transfer, or RGB `weights_mask`), keeping shading when `keep_shading=true`.
- `lock` and `quantise`: exact snap of every selected active pixel to `palette` or `colors` Oklab/Lab k-means++ centroids, with `dither` (`none`, `ordered` 8x8 Bayer, or serpentine `floyd_steinberg`), optional `defringe=true` and optional mode-P `indexed=true` output.
- `key`: fill closed 4-connected line-art regions from a painted `key` stroke image or registered `key_ink`+`key_paint` cels while preserving ink lines; also writes `ids.png`, `holes.png` and `paint.json`.

## Example brief

```json
{"goal": "recolour", "input": "$image", "mode": "shift", "hue": 30}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe recolour --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `mask` | `image` | Optional | Optional source-sized grayscale or binary mask (white edits, black preserves, grey blends). |
| `protect` | `image` | Optional | Optional source-sized grayscale protection mask (white stays untouched). |
| `weights_mask` | `image` | Optional | Optional RGB tint weight mask weighting 1 to 3 palette colours in map mode. |
| `match_image` | `image` | Optional | Optional reference image whose colour distribution is transferred in map mode. |
| `match_mask` | `image` | Optional | Optional mask selecting the reference region in match_image (requires match_image). |
| `key` | `image` | Optional | Optional painted colour key (strokes or fills) for closed line-art regions in key mode. Supply either key or both key_ink and key_paint, not both. |
| `key_ink` | `image` | Optional | Optional key line-art cel paired with key_paint in key mode (cannot be combined with key). |
| `key_paint` | `image` | Optional | Optional key paint cel paired with key_ink in key mode (cannot be combined with key). |
| `mode` | `str` · `"shift"`, `"map"`, `"lock"`, `"quantise"`, `"key"` | `"shift"` | Recolour operation: shift, map, lock, quantise or key. |
| `space` | `str` · `"oklab"`, `"lab"`, `"srgb"` | `null` | Working colour space (defaults to lab for shift, oklab otherwise; shift rejects srgb). |
| `shift` | `list` | `null` | Three-element [dL, da, db] offset in -200..200 in CIE Lab or Oklab. |
| `hue` | `num` · -360 to 360 | `0` | Cylindrical hue rotation in degrees. |
| `chroma` | `num` · -200 to 200 | `0` | Additive cylindrical chroma delta; in oklab from -1 to 1, a strong colour has about 0.3. |
| `chroma_scale` | `num` · 0 to 10 | `1` | Multiplicative cylindrical chroma scale factor. |
| `lightness` | `num` · -100 to 100 | `0` | Additive lightness delta, from black to white in both spaces. |
| `color` | `str` | `null` | Single #rrggbb target colour for map or lock (cannot be combined with palette; rejected in quantise). |
| `palette` | `list` | `null` | List of #rrggbb target colours for map (up to 256; 1..3 with weights_mask) or lock (up to 1024; 255 with indexed=true). Cannot be combined with color; rejected in quantise. |
| `source_palette` | `list` | `null` | Optional 1-to-1 #rrggbb source swatches matching palette length in map mode. |
| `colors` | `int` · 1 to 1024 | `null` | Target colour count for quantise (required) or auto-fitted lock (max 255 with indexed=true). |
| `keep_shading` | `bool` | `true` | Preserve source relative luminance shading in map mode. |
| `dither` | `str` · `"none"`, `"ordered"`, `"floyd_steinberg"` | `"none"` | Dithering strategy for lock and quantise modes. |
| `indexed` | `bool` | `false` | Also write a verified mode-P indexed.png when locking with binary alpha. |
| `alpha_threshold` | `int` · 1 to 255 | `null` | Optional alpha binarisation threshold (1..255) for hard-edged sprite or indexed lock. |
| `defringe` | `bool` | `false` | Strip background colour fringe from fractional-alpha edges in Oklab before locking. |
| `edge_unmix` | `bool` | `true` | Unmix anti-aliased pixels at hard mask boundaries in linear light to prevent colour halos. |
| `protect_dark_lines` | `num` · 0 to 100 | `null` | Optional CIE Lab L* threshold below which dark ink outlines taper to unchanged. |
| `tint` | `str` | `null` | Optional #rrggbb midtone for monochrome black-mid-white luminance tinting in map mode. |
| `paper` | `list` | `[255, 255, 255]` | RGB byte triplet of paper background for opaque line art in key mode. |
| `paper_tolerance` | `int` · 0 to 128 | `16` | Paper byte tolerance on anti-aliased opaque line art in key mode. |
| `align` | `str` · `"bounds"`, `"canvas"` | `"bounds"` | Registration mode for (key_ink, key_paint) pairs in key mode. |
| `min_overlap` | `num` · 0 to 1 | `null` | Minimum overlap fraction for bipartite region assignment in key mode. |
| `extract` | `object` | `null` | Optional {ink_min, paper_tolerance?, gap_px?} pigment extraction and gap bridging in key mode (integers: 0 <= paper_tolerance < ink_min <= 255, gap_px in 0..64). |
| `max_out_of_palette` | `int` · at least 0 | `null` | Integrity bound on out-of-palette pixels in lock or quantise mode. |

## Outputs

Primary file `recoloured.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `recoloured.png` | `image` | Yes |
| `palette.json` | `metadata` | Yes |
| `25d.json` | `asset25d` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `outside_unchanged` | Structural |
| `alpha_preserved` | Structural |
| `out_of_palette_pixels` | <= `max_out_of_palette` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 4 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect mask boundaries, anti-aliased edges, shading gradients and palette adherence at target resolution.

Use `./art describe recolour --full` for integrity overrides.
