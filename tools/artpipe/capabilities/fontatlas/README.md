# fontatlas

Pack Unicode glyphs with BMFont and web metrics.

Install with `./art setup --tools fontatlas` (Linux x86-64; it compiles, so it needs cmake, a C++ compiler and the FreeType and libpng development files). Supply a TTF or OTF you can redistribute as an atlas. The bitmap is white with coverage in alpha. Read MSDF and MTSDF as linear data. JSON uses msdf-atlas-gen bounds with bottom origin. Pair spacing comes from the font's kern or GPOS table; the GPOS fallback uses at most 256 non-space, non-combining, non-wide/fullwidth characters. BMFont text uses integer pixels and top origin. Complex scripts still require shaping. Atlas modes require `msdf-atlas-gen`; artwork also requires the `regex` package.
For one directional run set `"artwork":{"direction":"rtl","language":"ar","features":["liga=1"]}`. Requires hb-shape and hb-view with --ink and --draw. Uses bitmap mode, with no atlas generator or BMFont output. Ordinary atlas modes also emit bundle-eligible `atlas.fnt`.
atlas.png contains transparent artwork. atlas.json records exact text, glyph IDs, codepoint clusters, pen origin (baseline), advance and positions in top-left pixels. Fallback first tries whole words then graphemes. Check joins across font changes. Separate mixed directions before shaping. Check font rights.

## Example brief

```json
{"goal": "fontatlas", "input": "$font", "charset": " AV0123"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe fontatlas --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `font` | Required |  |
| `fallback` | list of `font` | Optional | Ordered additional fonts for artwork only; artwork is required. |
| `charset` | `str` | Required | Literal characters, including spaces. Missing glyphs fail the step. Artwork rejects codepoints below 32 and charsets longer than 4096 characters. |
| `mode` | `str` · `"bitmap"`, `"msdf"`, `"mtsdf"` | `"bitmap"` |  |
| `size` | `int` · at least 1 | `32` | Pixels per em. Artwork requires size <= 4096. |
| `pxrange` | `num` · above 0 | `null` | Distance field range in pixels. Defaults to 4 for MSDF and MTSDF. Requires msdf or mtsdf mode. |
| `artwork` | `object` | `null` | Render charset literally once. Set direction (ltr, rtl, ttb), language, features (OpenType tag list) and color (#RRGGBB). Requires bitmap mode, a canvas of at most 32,000,000 pixels, and visible outlines. |

## Outputs

Primary file `atlas.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `atlas.png` | `image` | Yes |
| `atlas.json` | `fontlayout` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `glyphs` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check baselines, pair spacing, accents and distance-field edges at display size.

Use `./art describe fontatlas --full` for integrity overrides.

## Results

- 6/7 showcase examples marked `works` and 1 marked `limitation` on 2026-12-16 (`output/showcase/fontatlas/showcase.json`).

## Known issues

- “A common baseline cannot match the visual weight of two faces.” (`output/showcase/fontatlas/showcase.json`, `score`)
