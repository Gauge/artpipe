# colordeliver

Bake OpenColorIO display frames and a matching look LUT.

Install with `./art setup --tools colordeliver` on Linux x86-64 CPython 3.12. Run `python tools/artpipe/capabilities/colordeliver/example.py | ./art run -`. Supply an RGB(A) image or naturally sorted PNG frames and a linear working space. Explicit source overrides profile metadata. The strip shows the first input and display output. The red-fast .cube samples the full source-to-display transform on [0,1]. Counts cover rounded 8-bit RGB codes that require clamping to 0–255, including hidden colour. List data maps separately under maps for byte-identical copies.

Use master "half" or "float" for linear EXR files with premultiplied alpha in masters/ (FFmpeg), before exposure and display, with unclamped ranges and decoded errors in clipping.json. Supply single RGB(A) EXR, 8/16-bit PNG or TIFF, or PNG frames. Use explicit source and linear working spaces. ICC tags on input do not override source. Use alpha "premultiplied" to unassociate in source space (zero alpha becomes black). Read a master back via @id/masters/000000.exr with source set to its working space and alpha "premultiplied" for RGBA. Keep extra data passes separate in maps.

Use print {"trim_mm":[120,180],"dpi":300,"bleed_mm":3,"safe_mm":5,"intent":"relative","matte":"#ffffff"} with a single artwork and an sRGB display transform. The illustration should include bleed. Centre crop to the outer dimensions rounded to pixels. For transparency supply a matte. Use icc for a supplied RGB or CMYK destination, otherwise sRGB. Intents are perceptual, relative, saturation and absolute. print.tif embeds the profile and DPI. proof.png converts those pixels back to sRGB, guides.png marks trim and safe rectangles. print.json reports source resolution, separations, achieved size and round-trip shift. This RGB proof estimates colour shift without simulating paper or press conditions.

## Example brief

```json
{"goal": "colordeliver", "input": "$image", "source": "sRGB Encoded Rec.709 (sRGB)", "working": "ACEScg", "display": "sRGB - Display", "view": "Un-tone-mapped"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe colordeliver --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` or `directory` or `exr` | Required |  |
| `maps` | list of `image` | Optional | Data maps to copy verbatim. |
| `icc` | `icc` | Optional | Output RGB or CMYK profile for print. |
| `source` | `str` | Required |  |
| `working` | `str` | Required |  |
| `display` | `str` | Required |  |
| `view` | `str` | Required |  |
| `config` | `str` | `"cg-config-v4.0.0_aces-v2.0_ocio-v2.5"` | OpenColorIO built-in config name. |
| `exposure` | `num` | `0` | Stops applied as a gain in linear working space. |
| `cube_size` | `int` · 2 to 129 | `17` |  |
| `master` | `str` · `"half"`, `"float"` | `null` | Write a linear working-space EXR per frame before exposure. |
| `alpha` | `str` · `"straight"`, `"premultiplied"` | `"straight"` | Input association. Display frames are straight, EXR masters use premultiplied linear colour. |
| `print` | `object` | `null` | Physical trim size in mm, DPI, optional bleed and safe inset in mm, intent and matte. |

## Outputs

Primary file `frames` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `frames` | `directory` | Yes |
| `look.cube` | `lut` | Yes |
| `comparison.png` | `image` | Yes |
| `clipping.json` | `clipping` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `bypass` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check the display and view, transparency, clipping counts and LUT interpolation near black.

Use `./art describe colordeliver --full` for integrity overrides.

## Results

- 4/6 showcase examples marked `works` and 2 marked `limitation` on 2026-12-16 (`output/showcase/colordeliver/showcase.json`).
- “The CMYK proof loses depth in the dark blue alley. The float EXR keeps the original tonal range for later grading.” (`output/showcase/colordeliver/showcase.json`, `delivery26rain`)
- “The float master retains blue values above 1.31. The display and print versions clip highlights in the sky.” (`output/showcase/colordeliver/showcase.json`, `delivery26fjord`)
