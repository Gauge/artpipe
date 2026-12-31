# lod

Build aligned static GLB levels of detail and compare their UVs and silhouettes.

Feed a static GLB directly or via `meshprep` for a grounded, UV-baked source. Run `./art run workflows/artpipe/lod.json`.
A level loses detail but keeps the closed outer shape: a loose piece that would leave its place by 2 % of the model keeps more triangles than the ratio asks, and only tiny pieces vanish. A model of many small pieces therefore stays above its ratio.
Ratios decrease and switch distances increase from the original at zero. Distances use camera-to-pivot metres.
`lod.json` lists measured counts, bounds, UV0 coverage, `moved` (how far a surface moved, share of the size) and `opened` (share of the worst side that changed). `require_uv` rejects missing UVs. `max_flat_uv` limits zero-area UV triangles per level.
The contact sheet compares front, side and top silhouettes at 192 px per view. `min_iou` checks every reduction against the source.
Read `@asset/lod1.glb` for the first reduction. Feed `@asset` (original) to `collision` for world-aligned colliders on solid meshes.
Use preserve_materials:["foliage"] to keep crossed leaf cards intact on a branching plant. Ratios then apply to the remaining geometry. Names must be unique within the GLB. The silhouette check uses geometry and ignores texture transparency.

## Example brief

```json
{"goal": "lod", "input": "$mesh", "levels": [[0.5, 5], [0.25, 12]]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe lod --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `levels` | `list` | Required | [triangle ratio relative to source, switch distance in metres] pairs. Pieces that hold the shape together keep more. |
| `require_uv` | `bool` | `false` |  |
| `min_iou` | `num` · 0 to 1 | `null` |  |
| `max_opened` | `num` · 0 to 1 | `null` | Refuse a level when, seen from any of 14 sides, more than this share of the shape is gone, new or a twentieth deeper. Default 0.15. |
| `max_flat_uv` | `int` · at least 0 | `null` |  |
| `preserve_materials` | `list` | `[]` | Skip welding and reduction on objects using any of these exact material names. |

## Outputs

Primary file `lod0.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `lod0.glb` | `glb` | Yes |
| `lod.json` | `lod` | Yes |
| `silhouettes.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `silhouette_iou` | >= `min_iou` |
| `opened` | <= `max_opened` |
| `flat_uv_triangles` | <= `max_flat_uv` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 10 | 3 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check collider fit, seams and silhouette changes at the specified switches.

Use `./art describe lod --full` for integrity overrides.

## Known issues

- Far levels of detail can introduce shading marks or UV distortion even when triangle reduction is moderate; inspect each LOD.
