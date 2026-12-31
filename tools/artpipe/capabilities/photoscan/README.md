# photoscan

Register measured photos and fuse overlapping depth estimates into a textured metric GLB.

Run `python tools/artpipe/capabilities/photoscan/example.py | ./art run -` with the Artpipe interpreter for a measured test plane.
Use a fixed lens and lighting, a static textured subject and undistorted, same-size opaque sRGB views. Supply OpenCV intrinsics in pixels. Top-left pixel centre is (0,0).
Measure targets in metres in a shared right-handed, +Y up frame. Give their image positions in each view, then in the holdout. Use null for missing targets, with at least four well-spread points visible per view.
Keep the box in front of every camera. Get overlap and parallax between nearby views. Start with modest crops. CPU work grows with pixel count, planes and views. Grid memory grows with resolution cubed.
The solve fits each camera from targets, sweeps depth planes against nearby views and fuses supported depths on a voxel grid. The GLB keeps world coordinates. Its sRGB texture includes captured light.
texture.png tiles the source views in row order. confidence.png uses the same UVs and shows depth agreement with other cameras, weighted by proximity within the reported band. White requires agreement across all views. Occluded or unknown samples contribute zero.
scan.json records world-to-OpenCV poses, reprojection errors, mesh scale, held-out coverage and mean absolute sRGB error on covered pixels. The holdout contributes only to evaluation. Prediction uses the embedded texture without relighting. Transparent prediction pixels have no surface.
Mark independently measured segments on the holdout. Uncovered endpoints fail. Set limits to gate subsequent steps. Review before chaining `@asset` to meshprep. Its automatic repair can fail on open scans or rescale them. Supply a registered closed UV target (`low`) and `cage` for a controlled bake.
Low contrast, reflection, occlusion and repeated patterns can leave holes or false surfaces. Expect open edges, disconnected parts and seams. No automatic lens calibration, hidden backs or hole filling.

## Example brief

```json
{"goal": "photoscan", "views": ["$left", "$center", "$right"], "holdout": "$check", "intrinsics": [120, 120, 64, 48], "anchors": [[-0.5, 0.4, 0], [0.5, 0.4, 0], [0.5, -0.4, 0], [-0.5, -0.4, 0]], "pixels": [[[36, 16], [116, 16], [116, 80], [36, 80]], [[24, 16], [104, 16], [104, 80], [24, 80]], [[12, 16], [92, 16], [92, 80], [12, 80]], [[18, 16], [98, 16], [98, 80], [18, 80]]], "bounds": [[-0.68, -0.5, -0.15], [0.68, 0.5, 0.15]], "distances": [[44, 48, 84, 48, 0.5]], "resolution": 80, "planes": 32}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe photoscan --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `views` | list of `image` | Required | At least three overlapping photographs. |
| `holdout` | `image` | Required | Separate camera view reserved for verification. |
| `intrinsics` | `list` | Required | [fx, fy, cx, cy] in pixels. |
| `anchors` | `list` | Required | Measured [x,y,z] positions in metres. |
| `pixels` | `list` | Required | One list per view, holdout last. Each list gives [u,v] or null for each anchor. |
| `bounds` | `list` | Required | Box corners [[xmin,ymin,zmin],[xmax,ymax,zmax]] in metres. |
| `distances` | `list` | Required | Independent held-out segments [u1,v1,u2,v2,metres] with integer pixel endpoints. |
| `resolution` | `int` · 16 to 256 | `128` | Grid cells on the longest box axis. |
| `planes` | `int` · 8 to 512 | `64` | Inverse-depth samples per view. |
| `max_distance_error_m` | `num` · at least 0 | `null` | Maximum absolute segment length error in metres. |
| `max_reprojection_px` | `num` · at least 0 | `null` | Peak anchor reprojection error in pixels. |
| `max_mae` | `num` · 0 to 1 | `null` | Mean absolute error in sRGB [0,1]. |
| `min_coverage` | `num` · 0 to 1 | `null` | Minimum covered fraction of the held-out frame. |

## Outputs

Primary file `scan.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `scan.glb` | `glb` | Yes |
| `scan.json` | `json` | Yes |
| `texture.png` | `image` | Yes |
| `confidence.png` | `image` | Yes |
| `prediction.png` | `image` | Yes |
| `residual.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `distances_measured` | Structural |
| `distance_error_m` | <= `max_distance_error_m` |
| `reprojection_px` | <= `max_reprojection_px` |
| `mae` | <= `max_mae` |
| `coverage` | >= `min_coverage` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `cv2`, `skimage`, `trimesh` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 8 | 3 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare the held-out photo with prediction.png, its coverage and the independent distances. Check disconnected parts, holes, UV seams and scale before meshprep.

Use `./art describe photoscan --full` for integrity overrides.

## Known issues

- Dark, glossy or featureless surfaces and stepped geometry can leave gaps or multi-millimetre distance errors.
