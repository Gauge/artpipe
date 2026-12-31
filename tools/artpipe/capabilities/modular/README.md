# modular

Build one named, grid-aligned GLB at a time and carry a kit index between runs.

Metres, +Y up, left front floor pivot [0,0,0]. X spans bays, stairs climb toward +Z. Align right and left anchors or turn +X toward +Z and join right_front to left_back. Door hinge anchors are on the front face. Each box is a separate collider. Exclude door leaves for open clearance. Slopes, gables, hulls and sheets have mesh geometry only.
Use kit:"@wall/module.json" or kit:"@tree/plant.json" to extend an index. Each GLB stands alone. Reuse its step with the current kit and an explicit piece name to edit it. Keep earlier runs for the recorded references and hashes. The snap grid constrains outer size, leaving internal details free.
Window frames are open unless inset creates panes. A gable is a triangular infill of the given width and apex height, extruded by depth, with anchors ridge_front and ridge_back. Roof thickness is vertical. A trim runs along X. Sheet height sets elevation for a flat water or ground surface. Set profile.rows for sheet depth subdivisions (default bays).
For broken masonry or voxel shapes use part:"blocks" and profile.blocks as [[name,[x0,y0,z0],[x1,y1,z1]], ...]. Supply disjoint boxes spanning the declared size. Internal faces remain.
For rocks or cliffs use part:"hull" with profile.subdivisions (0..5, default 2), roundness (0 box to 1 sphere, default 1), variation (0..1 seeded radial displacement, default 0) and smooth (default false).
Materials resolve by node, then role (post, panel, slope, etc.), then surface. For example {"panel":{"id":"clay","albedo":0},"post1":{"color":"#987654"}}. Box projection on hulls gives approximate density. Use band to fit V to a top-origin horizontal trim strip while U repeats. Albedo alpha enables blending. For a single decal use a sheet as wide and deep as its map dimensions divided by texels_per_meter. See workflows/artpipe/modular.json.
profile.bevel cuts every box edge back by that many metres, capped at 40% of each extent, and keeps exact bounds. Roof slopes cut only their rake edges. profile.wear in 0..1 shortens each box's three chamfer widths by seeded random fractions, so pieces with different seeds vary. Both default to 0.
Any of shade, toony, shift, rim, outline or outline_color adds VRMC_materials_mtoon 1.0 to that material and keeps the PBR fallback. shade (#rrggbb) multiplies the albedo map in shadow, default the base color. toony 0..1 (default 0.9) hardens the light-to-shade edge, shift -1..1 moves it, rim adds a fresnel color and outline sets a world-space outline width in metres with outline_color. Renderers without MToon show the PBR material.

## Example brief

```json
{"goal": "modular", "part": "wall", "width": 4, "height": 3, "depth": 0.2, "bays": 3, "profile": {"inset": 0.03}}
```

## Options

See `./art describe modular --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `kit` | `meshinfo` | Optional | Previous module.json or branching plant.json. Inherit the grid and density and keep other pieces by reference. |
| `maps` | list of `image` | Optional | Aligned texture inputs indexed from zero. Accepts materialset albedo, OpenGL normals and packed ORM. |
| `part` | `str` · `"wall"`, `"door"`, `"stairs"`, `"table"`, `"floor"`, `"roof"`, `"window"`, `"trim"`, `"fence"`, `"bridge"`, `"blocks"`, `"hull"`, `"sheet"`, `"gable"` | Required |  |
| `width` | `num` · above 0 | Required |  |
| `height` | `num` · at least 0 | Required |  |
| `depth` | `num` · above 0 | Required |  |
| `bays` | `int` · at least 1 | `1` | Sections along X, stair treads or roof sections along Z, or sheet columns. |
| `profile` | `object` | `{}` | Section dimensions in metres. Use thickness for frames, posts, rails or treads, inset for recesses, gap for doors or floor seams. bevel chamfers box edges in metres and wear in 0..1 reduces it per box by seed. See the guide for blocks, hull and sheet fields. |
| `uv_scale` | `num` · above 0 | `null` | Legacy metres per 512 px repeat, default 1. Alternative to texels_per_meter. |
| `piece` | `str` | `null` | Stable piece name, default part. Explicitly reuse a name to replace only that record. |
| `grid` | `num` · above 0 | `null` | Snap interval in metres for outer dimensions. Defaults to 0.001 or finer. |
| `texels_per_meter` | `num` · above 0 | `null` | UV density for actual map sizes, or a 512 px reference without maps. Default 512. |
| `materials` | `object` | `{}` | Node, role or surface fallback to {id, color:#rrggbb, opacity, roughness, metallic, albedo, normal, orm, band:[top,bottom], shade, toony, shift, rim, outline, outline_color}. Map values index maps. Factors are 0..1. |

## Outputs

Primary file `module.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `module.glb` | `glb` | Yes |
| `module.json` | `meshinfo` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `fit` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `trimesh`, `PIL`, `scipy` |
| Solid | Yes |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check snap planes, openings, UV seams, material IDs, hull silhouettes and card or sheet visibility at scale.

Use `./art describe modular --full` for integrity overrides.
