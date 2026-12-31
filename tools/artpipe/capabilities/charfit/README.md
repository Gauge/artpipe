# charfit

Fit a pre-aligned garment to a rigged GLB and export skinned variations.

Results vary from one input to the next. Look at each one before you use it.

Run `./art run workflows/artpipe/charfit.json` for a procedural mannequin. Pass a rig (e.g. `@bound` from `rig`) and one unskinned garment GLB in the same rest frame.
`rig` nearest-face transfer and normalization bind every garment mesh. The optional mask removes intersecting or nearby body faces on the exported copy.
`fitted.glb` is the base. Each style writes `styleN.glb` starting at 1, indexed by `fit.json`.
`sockets` maps empty node names to joint names at joint origins. `morphs` maps existing target names to weights in [0,1] across matching parts. `color` replaces garment materials with linear RGB.
Masking uses the base rest shape only. Check for gaps at hems and under motion or morphs.
Use "transfer_morphs":["Expand"] with a named body target, for example from rig morph_targets. A style weight then drives both body and garment. fit.json reports surface distance and intersecting triangle pairs at rest and full weight before masking. Nearby layers can pick up motion from the wrong side. Review all extremes.
For a close, pre-aligned shell try clearance=0.004 and allow_open=true. Use outward-facing donor triangles. fit.json records intersecting triangle pairs before and after adjustment. Inspect folds, thin layers and coarse faces, which can still cross between vertices.

## Example brief

```json
{"goal": "charfit", "input": "$rig", "garment": "$clothes", "mask_distance": 0, "styles": [{"name": "alternate", "sockets": {"Pin": "Spine"}, "morphs": {"Expand": 0.5}, "color": [0.3, 0.5, 0.8]}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe charfit --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `garment` | `glb` | Required |  |
| `body` | `str` | `null` | Skinned node supplying weights and mask. Required for multiple skinned meshes. |
| `max_influences` | `int` · 1 to 8 | `4` |  |
| `mask_distance` | `num` · at least 0 | `null` | Omit to keep all body faces. Zero masks intersections. Positive adds nearby face centres in metres. |
| `styles` | `list` | `[]` | Each object has a name plus optional sockets, morphs and garment color. |
| `transfer_morphs` | `list` | `[]` | Body morph names to transfer to all garment meshes by nearest triangle interpolation before masking. |
| `allow_open` | `bool` | `false` | Allow intentional boundaries such as seams or hems during topology checks. |
| `clearance` | `num` · at least 0 | `null` | Move garment vertices out to this distance in metres along the nearest body triangle normal before binding. |

## Outputs

Primary file `fitted.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `fitted.glb` | `glb` | Yes |
| `fit.json` | `fit` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 10 | 3 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect seams, socket placement and deformation on the intended skeleton.

Use `./art describe charfit --full` for integrity overrides.

## Known issues

- Wide, rigid or thick garments can still intersect the body or nearby layers at rest and at full morph weight; inspect intersection counts in fit.json.
- Transferred expansion morphs can balloon loose garments or separate seams at extreme weights.
