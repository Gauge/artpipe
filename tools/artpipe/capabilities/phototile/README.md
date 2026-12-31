# phototile

Rectify a measured surface and make a repeating texture.

Provide your own photograph and bind its path as `photo` in the example below. Regular features such as bricks and boards can fail to line up where the tile repeats. Use opaque sRGB shots. Measure a convex rectangle in TL, TR, BR, BL order. The same linear RGB gains apply to both exposures. Specify crossed_corners if the camera moved. A crossed shot replaces glare pixels, otherwise the mask flags them for repair. With glare omitted, only clipped whites are flagged and a crossed shot supplies the whole crop. Light that falls off across the photo would repeat as waves, so `even_light` takes it out. Set it to false for a surface whose own colour changes slowly from side to side. The tile step corrects boundaries. Shading is the range of quadrant mean luma in byte units, including real surface variation.

For registered photometric capture, supply the first diffuse image as `input`, the remaining images in `views` and one direction toward each light in `lights` (+X right, +Y up, +Z toward camera). Use opaque, equal-power sRGB shots with identical exposure and camera. Use crossed shots as diffuse and optionally matching `parallel` shots for the peak positive linear difference in specular.png. This measures sampled highlights, not a BRDF or roughness. A zero-based `holdout` excludes one direction and saves its diffuse prediction and absolute linear residual as sRGB plus linear MAE. known.png excludes black, clipped and invalid training pixels. confidence.png measures fit, not calibration accuracy. Shadows, motion and interreflection bias the solve.

The same corners rectify every shot. normal.png (+Y up) and all response maps align with crop.png. Only albedo.png receives the repeat correction. glare.png marks unknown samples.

## Example brief

```json
{"goal": "phototile", "input": "$photo", "corners": [[8, 6], [118, 10], [124, 88], [3, 90]], "metres": [0.24, 0.16], "ppm": 500, "reference": [0, 0, 4, 4, 128, 128, 128], "glare": 245}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe phototile --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `crossed` | `image` | Optional | Cross-polarized shot in matching exposure. |
| `views` | list of `image` | Optional | Registered diffuse images after input. |
| `parallel` | list of `image` | Optional | Matching parallel-polarized exposures including the first. |
| `corners` | `list` | Required | Four source pixel centres clockwise from top left. |
| `crossed_corners` | `list` | `null` | Four convex clockwise pixel centres for crossed. Requires crossed. |
| `metres` | `list` | Required | Positive measured [width, height]; metres * ppm must be at least 3x3 pixels. |
| `ppm` | `num` | Required | Positive pixels per metre. |
| `reference` | `list` | `null` | Seven integers [x,y,w,h,R,G,B] (x,y >= 0, w,h >= 1, R,G,B in 1..255). |
| `glare` | `num` · 0 to 255 | `null` | Minimum mean RGB byte drop to crossed shot, or single-shot brightness. Cannot be combined with lights. |
| `lights` | `list` | `null` | At least three nonzero [x,y,z] directions (one per diffuse shot, including input; len(views) = len(lights) - 1). Cannot be combined with crossed or glare. |
| `even_light` | `bool` | `true` | Take out light that falls off across the photo (applied when lights is omitted and min output side >= 48 px). capture.json says how much there was. |
| `holdout` | `int` · at least 0 | `null` | Excluded relighting index from zero (requires at least four views). Writes relit.png and residual.png. |

## Outputs

Primary file `albedo.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `albedo.png` | `image` | Yes |
| `crop.png` | `image` | Yes |
| `glare.png` | `image` | Yes |
| `repeat-check.png` | `image` | No |
| `capture.json` | `capture` | Yes |
| `25d.json` | `asset25d` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `repeat` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect seams, highlighted pixels and low-frequency shading across repeats.

Use `./art describe phototile --full` for integrity overrides.

## Known issues

- Regular patterns such as bricks and boards do not line up when made to repeat.
- Clipped bright areas stay unknown and must be masked out.
