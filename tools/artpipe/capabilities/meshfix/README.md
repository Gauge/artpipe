# meshfix

Repair a static GLB: weld seams, drop loose bits and double faces, close holes, or rebuild it as one solid.

The default repair keeps materials, UVs and all sound faces. fix.json compares open edges, non-manifold edges, parts and triangles before and after, and lists what was dropped or filled. Problems that remain are listed under remaining and do not stop the step.
A patch is flat and has one colour. Repaint a large one with a texture step.
Use solid for crossing or doubled shells that the default leaves non-manifold, for example before fracture or printing. It keeps the base colour only: relief, gloss and glow maps are lost.
Use max_hole for a model with wanted openings, such as a cup or a room.

## Example brief

```json
{"goal": "meshfix", "input": "$glb"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe meshfix --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `fill_holes` | `bool` | `true` | Close open borders with a patch that takes a fitting piece of the texture, or the typical colour of the rim. |
| `max_hole` | `num` · 0 to 1 | `1` | Leave holes open when their widest span is above this share of the model size. 1 closes all. |
| `min_part` | `num` · 0 to 1 | `null` | Drop loose parts smaller than this share of the model size. 0 keeps all. Default 0.01, and 0.1 for pieces that float free after solid. |
| `solid` | `bool` | `false` | Rebuild the surface as one closed skin with voxels, and paint it with the colours it had, on one new picture. |
| `resolution` | `int` · 16 to 512 | `256` | Voxels along the longest side for solid. Walls thinner than one voxel can vanish. |
| `texture_size` | `int` · 256 to 4096 | `2048` | Width of the new colour picture for solid. |
| `smooth` | `int` · 0 to 50 | `0` | Smoothing passes, for noisy scans. |
| `max_triangles` | `int` · at least 4 | `null` | Reduce to about this count. |

## Outputs

Primary file `model.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `model.glb` | `glb` | Yes |
| `fix.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | Unknown | 4 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Look into former holes from several sides and check that thin parts are still there.

Use `./art describe meshfix --full` for integrity overrides.
