# camfit

Fit a centered pinhole camera and project a painting onto measured planes.

Run `./art run workflows/artpipe/camfit.json`. Replace the tile source with your painting via `input`.
Group at least two segments [u1,v1,u2,v2] per vanishing axis (x, y or z). Supply two or three orthogonal groups.
Give at least three noncollinear measured anchors [x,y,z,u,v]. Pixels start at the upper left edge. World units are metres, Y up.
Use a centered square-pixel pinhole. If two finite vanishing points are unavailable, supply `focal_px`.
Each plane is [origin, edge A, edge B], three XYZ vectors spanning a measured parallelogram. Optional `density` sets texels per metre.
scene.json records world-to-OpenCV pose and the camera-relative glTF transform. `max_error_px` gates peak anchor or line residual.
This uses diorama's Blender playback and scene writer. Hidden surfaces, lens distortion and occlusion removal need separate work.

## Example brief

```json
{"goal": "camfit", "input": "$room", "lines": {"x": [[32, 32, 60.44444, 37.33333], [32, 16, 60.44444, 10.66667]], "z": [[32, 32, 4.57143, 41.14286], [32, 16, 4.57143, 6.85714]]}, "anchors": [[0, 0, 0, 32, 32], [4, 0, 0, 60.44444, 37.33333], [0, 0, 4, 4.57143, 41.14286], [0, 3, 0, 32, 16], [4, 3, 0, 60.44444, 10.66667], [0, 3, 4, 4.57143, 6.85714]], "proxies": [[[0, 3, 0], [5, 0, 0], [0, -3, 0]], [[0, 3, 0], [0, 0, 5], [0, -3, 0]], [[0, 0, 0], [5, 0, 0], [0, 0, 5]], [[0, 3, 0], [5, 0, 0], [0, 0, 5]]]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe camfit --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `lines` | `object` | Required |  |
| `anchors` | `list` | Required |  |
| `proxies` | `list` | Required |  |
| `focal_px` | `num` · above 0 | `null` |  |
| `density` | `num` · above 0 | `null` |  |
| `max_error_px` | `num` · at least 0 | `null` |  |

## Outputs

Primary file `scene.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `scene.glb` | `glb` | Yes |
| `scene.json` | `scene` | Yes |
| `layers` | `directory` | Yes |
| `reference.png` | `image` | Yes |
| `preview.webp` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `error_px` | <= `max_error_px` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 8 | 10 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare reference.png with the painting, then inspect preview.webp for uncovered edges.

Use `./art describe camfit --full` for integrity overrides.
