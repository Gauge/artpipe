---
audience: caller
covers: [tools/artpipe/tile3d*.py]
verified: 9c95d04e5
---
# tile3d: turn tile art into meshes
Read when: building floors, edges, walls or ramps from a tile sheet

```sh
./art plan '{"goal":"tile3d","input":"workflows/artpipe/tile3d.xpm","tiles":[0,{"tile":1,"role":"wall","floor":0},{"tile":2,"role":"ramp"}]}' --save tile-meshes
./art doctor --job tile-meshes
```

Use a raster atlas or an `autotile` output. Match `tile_size`, `margin` and `spacing`. Indices start at zero at the top left and run across each row. List unique tiles as floor indices or objects with role and direction. `pixels_per_unit` controls world scale. `wall_height` sets the height of one level.

A wall rises at a boundary, an edge drops, and a ramp climbs toward its named direction. North means −Z. Set `ramp_style: "stairs"` for steps. A `floor` index adds a horizontal face at the base. Sides stay open. Texture coordinates preserve texel scale and the material uses alpha cutouts.

Use `collider: "trimesh"` for static faces, `"box"` for thin slabs or `"none"`. The colliders occupy a separate Collision scene in `tileset.glb`. Check `atlas.png` and `tile3d.json` for ordering and dimensions. See `./art describe tile3d --full` for fields. The [example job](../../../workflows/artpipe/tile3d.json) includes a rendered review.
