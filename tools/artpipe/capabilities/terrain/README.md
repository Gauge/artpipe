# terrain

Generate or erode a height field and export aligned terrain chunks, masks and a textured GLB.

Use an input heightmap or seeded noise. Set world_size and height_scale in metres. Choose mesh_step to control mesh density. Inspect heightmap.png, flow.png, slope.png, biome.png and normal.png alongside terrain.glb.

For independent blend masks use `"layers":[{"id":"base"},{"id":"ledge","slope":[35,90,10]},{"id":"cap","height":[0.8,1,0.12]}]`.
The first layer receives the remainder. Each later layer covers the previous ones where all its ranges match the eroded field. The third number gives the smooth fade distance outside each inclusive range (zero for a hard edge). Use normalized height and log flow in 0..1 and slope in degrees. Use lowercase IDs starting with a letter.
Linear `masks/ID.png` weights sum to 255 per pixel. The existing biome preview and GLB stay independent. For a surface the size of this patch, feed `@land/masks/base` and the other masks to [materialset layers](../materialset/README.md) with size = world_size × texels_per_meter. Reuse those masks when changing one material.

Pin the same seed, options and input maps across chunks. For size 129, chunk:[0,1,4,2] and [1,1,4,2] share their edge samples. Counts must divide size−1, or size for tileable fields. Mesh stride restarts within each chunk and always includes its last row and column.
The origin is the chunk centre at elevation zero. terrain.json records the pivot in the complete field, sample grid, map density and material ID. UVs and maps span the whole field. Tileable GLBs include a duplicate end sample with one UV repeat. Supply a periodic albedo for periodic fields. Skirts extend down from all four edges.
For a layered surface also pass the blend's normal and orm with albedo. They must match the albedo size and replace the heightfield normal texture and fixed roughness in terrain.glb only. terrain.json mesh_maps records each source. mtoon adds VRMC_materials_mtoon with the same keys as modular materials. Shade multiplies the albedo.

## Example brief

```json
{"goal": "terrain", "size": 128, "world_size": 100.0, "height_scale": 25.0, "ridge": 0.35, "hydraulic_iterations": 4000, "thermal_iterations": 15}
```

## Options

See `./art describe terrain --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Optional | Optional grayscale or 16-bit heightfield PNG to erode and mesh instead of procedural noise. |
| `albedo` | `image` | Optional | Square full-field albedo, such as a composite of terrain layers, embedded as opaque sRGB. The diagnostic preview still shows biome tints. |
| `normal` | `image` | Optional | Detail tangent normal map in glTF OpenGL convention, the size of albedo, such as a materialset layer blend. Replaces the heightfield normal texture in the GLB only. |
| `orm` | `image` | Optional | Packed occlusion, roughness and metalness the size of albedo. Replaces the fixed 0.9 roughness in the GLB. |
| `size` | `int` · 16 to 2048 | `128` | Heightfield width and height in samples. |
| `world_size` | `num` · 0.1 to 100000.0 | `100.0` | Horizontal terrain extent in metres along X and Z. |
| `height_scale` | `num` · 0.01 to 10000.0 | `25.0` | Vertical elevation scale in metres along +Y. |
| `octaves` | `int` · 1 to 10 | `5` | Fractal noise octaves for procedural synthesis. |
| `frequency` | `num` · 0.1 to 64.0 | `2.5` | Base spatial frequency across the patch. |
| `persistence` | `num` · 0.05 to 0.95 | `0.5` | Amplitude multiplier per octave. |
| `lacunarity` | `num` · 1.1 to 4.0 | `2.0` | Frequency multiplier per octave. |
| `ridge` | `num` · 0.0 to 1.0 | `0.0` | Blend from smooth fBM (0) to ridged multifractal (1). |
| `falloff` | `num` · 0.0 to 1.0 | `0.0` | Radial edge falloff weight for island borders. |
| `tileable` | `bool` | `false` | Wrap procedural noise, erosion and normals periodically. |
| `hydraulic_iterations` | `int` · 0 to 500000 | `4000` | Hydraulic erosion droplet count. |
| `thermal_iterations` | `int` · 0 to 200 | `15` | Thermal talus relaxation passes. |
| `talus_angle` | `num` · 5.0 to 85.0 | `38.0` | Thermal repose angle in degrees. |
| `erosion_strength` | `num` · 0.0 to 1.0 | `0.3` | Hydraulic erosion and deposition rate. |
| `water_level` | `num` · 0.0 to 0.95 | `0.18` | Normalized elevation below which water/shore masks activate. |
| `snow_level` | `num` · 0.05 to 1.0 | `null` | Normalized elevation above which highland mask activates. Defaults to 0.78 on tall ground and to none on low or gentle ground. |
| `cliff_angle` | `num` · 5.0 to 85.0 | `32.0` | Slope angle in degrees above which rock/cliff mask activates. |
| `chunk` | `list` | `null` | Export one chunk [x,z,columns,rows] using zero-based indices into equal subdivisions of the complete field. |
| `mesh_step` | `int` · 1 to 16 | `2` | Grid decimation stride for terrain.glb. |
| `skirt_depth` | `num` · 0.0 to 1000.0 | `0.0` | Optional vertical edge skirt depth in metres (0 leaves an open sheet). |
| `normal_convention` | `str` · `"opengl"`, `"directx"` | `"opengl"` | Tangent-space normal map Y axis convention. |
| `min_relief` | `num` · 0.0 to 1.0 | `null` | Optional acceptance threshold for normalized elevation range. |
| `layers` | `list` | `null` | Named base then overlays. Each overlay selects height, slope or flow with [low,high,feather]. Writes linear masks/ID.png. |
| `mtoon` | `object` | `null` | Add VRMC_materials_mtoon to the surface: shade and rim #rrggbb, toony 0..1, shift -1..1, outline width in metres and outline_color. Shade multiplies the albedo. |

## Outputs

Primary file `terrain.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `terrain.json` | `terrain` | Yes |
| `heightmap.png` | `image` | Yes |
| `normal.png` | `image` | Yes |
| `slope.png` | `image` | Yes |
| `flow.png` | `image` | Yes |
| `biome.png` | `image` | Yes |
| `terrain.glb` | `glb` | Yes |
| `preview.png` | `image` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `height_finite` | Structural |
| `relief` | >= `min_relief` |
| `layers_valid` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |
| Solid | No |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 4 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check erosion channels, seams, biome transitions, mesh scale and Y-up orientation.

Use `./art describe terrain --full` for integrity overrides.
