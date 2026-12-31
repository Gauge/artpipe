---
audience: caller
covers: [tools/artpipe/meshprep*.py]
verified: 573d3c586
---
# meshprep: prepare a static mesh for delivery
Read when: reducing geometry and baking textures to a delivery mesh

Supply an embedded binary glTF (`.glb`) without skins, animations or morph targets. The same restriction applies to `low` and `cage`. Use a copy for work before rigging.

```sh
./art make meshprep '{"input":"input/prop.glb","max_triangles":4000,"height":1.0,"texture_size":1024,"samples":4}'
```

Blender sets a ground-centre pivot and target height, repairs solids and bakes base colour, normals, packed occlusion/roughness/metallic and glow where present into `prop.glb`. Fine holes can close. Sheen, glass and transparency can be lost. Inspect seams, thin surfaces, `rear.png` and `glbcheck.json`. Use the verified `@geometry` from a step named `geometry` or see `./art route gameprop`.

In `projection.json`, check `raw.fallback_fraction` for surface still using default texels and `raw.fallback_triangles` for affected triangles. Black is a valid sample. Set `max_fallback_fraction`, `max_negative_z_fraction`, `max_zero_ao_fraction` or `max_miss_fraction` to enforce explicit limits. Invalid texture coordinates or empty geometry can still fail without limits. Check whether more triangles help before accepting degraded topology.

## Supplied bake target

Set `low` to a static closed mesh registered to the source. Omit `height` to keep the target’s scale. An optional `cage` must match its vertex order and triangle indices. Supply `pivot` in glTF +Y-up coordinates if you need a custom origin. Select the zero-based `uv_set` and a `uv_tile` of two integers `[u, v]` using Blender’s texture-coordinate axes. A straight-alpha colour `decal` overlays base colour in those coordinates.

Select extra maps with `bake_maps: ["curvature","thickness","ids"]` or a subset. `ids.png` uses one-based target material slots. Check misses, overlaps and stretch in `projection.json`. Its sampled overlap check can miss subpixel overlaps. Curvature and thickness are measured on triangles and can miss fine detail.
