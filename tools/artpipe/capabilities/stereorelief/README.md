# stereorelief

Triangulate the visible surface of a calibrated horizontal stereo pair.

Bind the two files as `left` and `right` in the example below. Use same-size views ordered left to right. For rectified images assume square pixels and centred principal point unless specified. Otherwise supply nested 3×3 camera and rotation matrices, flat OpenCV distortion vectors and left-to-right T in metres. Search positive disparities. The float TIFF stores axial metres, zero for missing, and confidence encodes 255/(1 + round-trip pixel error), zero for rejected matches. GLB uses left camera coordinates with +Y up and −Z forward. No back or hole filling.

## Example brief

```json
{"goal": "stereorelief", "left": "$left", "right": "$right", "calibration": {"focal_px": 140, "baseline_m": 0.08}, "disparities": 32}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe stereorelief --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `left` | `image` | Required |  |
| `right` | `image` | Required |  |
| `calibration` | `object` | Required | Rectified focal_px, baseline_m, optional cx, cy and cx_offset (right minus left), or OpenCV K1,K2,R,T and optional D1,D2. |
| `disparities` | `int` · 16 to 2048 | `64` | Search width in pixels, multiple of 16. |
| `block` | `int` · 1 to 255 | `5` |  |
| `tolerance` | `num` · at least 0 | `1` | Maximum round-trip disparity error in pixels. |
| `max_step_m` | `num` · at least 0 | `null` | Omit triangles spanning greater depth differences. Unset: where the shift between neighbouring pixels jumps by more than 1.5, so an object is not tied to what lies behind it. |
| `min_piece` | `num` · 0 to 1 | `0.01` | Drop loose pieces smaller than this share of the largest, and matches of even areas at outlines. 0 keeps all. |

## Outputs

Primary file `relief.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `relief.glb` | `glb` | Yes |
| `depth.tif` | `image` | Yes |
| `confidence.png` | `image` | Yes |
| `left.png` | `image` | Yes |
| `right.png` | `image` | No |
| `stereo.json` | `stereo` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2`, `trimesh` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect depth discontinuities, unsupported bridges, matching errors and texture alignment.

Use `./art describe stereorelief --full` for integrity overrides.

## Known issues

- Low-contrast, hazy or untextured subjects can drop out or take on the background depth.
