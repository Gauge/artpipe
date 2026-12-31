---
audience: caller
covers: [tools/artpipe/tile3d*.py]
verified: 4f35f1ff4
---
# tile3d: tile meshes
Read when: building floor, wall and ramp meshes from a tile sheet

Fields and defaults: `./art describe tile3d`.

Run `./art run workflows/artpipe/tile3d.json` to build a mesh library, inspect the GLB and render an isometric view.
For CPU-only export, use `./art make tile3d '{"input":"workflows/artpipe/tile3d.xpm","tiles":[0,{"tile":1,"role":"wall","floor":0},{"tile":2,"role":"ramp"}]}'`.

- Use a raster atlas or `@terrain` from an `autotile` step. Match its `tile_size` (pixels or `[width,height]`), `margin` and `spacing`. An error names the values that fit. Index tiles from zero across each row, starting at the top left.
- List unique `tiles` as floor indices or objects with `tile`, `role`, `direction` and optional `floor`. Each mesh spans the tile dimensions divided by `pixels_per_unit`. Set `wall_height` in world units.
- A `wall` rises one level along the selected boundary. An `edge` hangs down one level. Add `"floor":0` to a wall, edge or ramp for a horizontal tile at the base.
- A `ramp` rises one level toward `north` (default, −Z), `east`, `south` or `west`. Set `"ramp_style":"stairs","stair_count":4` for steps. Each surface has open sides.
- Surface UVs repeat and crop to keep texel scale. The lit material uses alpha cutouts and `texture_filter` of `nearest` (default) or `linear`.
- `collider` accepts `none`, `trimesh` for static faces or `box` for one-pixel-thick slabs. Collision meshes occupy the separate Collision scene in `tileset.glb`.
- The export includes `tileset.glb`, `atlas.png` and `tile3d.json`. The JSON records mesh indices and dimensions. The GLB shows one of each tile in a row.
