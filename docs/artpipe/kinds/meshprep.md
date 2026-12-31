---
audience: caller
covers: [tools/artpipe/meshprep*.py]
verified: 4f35f1ff4
---
# meshprep: a mesh made ready for a game
Read when: baking a heavy static mesh to a budget with clean textures

Run `./art make meshprep '{"input":"input/prop.glb","max_triangles":4000,"height":1.0,"texture_size":1024,"samples":4}'` on a self-contained GLB. The example shows the defaults.

- Blender sets a bottom-center pivot and scales the prop to `height` meters. It keeps closed geometry that fits the budget and otherwise takes the reduction closest to the source. Open meshes are closed first, on a finer grid if a wall is so thin that holes appear (about a minute more). Thin sheets get a wall. `shape_error` in `projection.json` is the mean distance to that shape.
- After Smart UV projection, CPU Cycles bakes base color, tangent normals, packed ORM (red occlusion, green roughness, blue metallic) and any glow from the original surface into `prop.glb`. Check `glbcheck.json` for bounds and topology.
- In `projection.json`, `raw.fallback_fraction` measures surface area still using default texels after filling. `fallback_triangles` counts affected triangles. Painted black surfaces count as valid samples.
- Projection fractions are report-only by default. Set `max_fallback_fraction` to `0.01` to reject more than 1% with `PROJECTION_FALLBACK`. Set `max_negative_z_fraction`, `max_zero_ao_fraction` or `max_miss_fraction` independently in [0, 1]. Empty meshes and invalid UVs always fail.
- Use `@geometry` as input after a `mesh` step named `geometry`, or see `./art route gameprop` for the prompt-to-GLB goal. Put the four controls under `meshprep` in that brief.
- A damaged input stops at once with its fault. Warnings name what the bake cannot keep (sheen, glass, transparency), a wrong unit, turned normals or too few triangles.
- Use opaque static meshes without skins, animations or morph targets. Inspect sharp edges, thin parts, seams and projection misses before shipping.

## Supplied bake target

```json
{"goal":"meshprep","input":"input/high.glb","low":"input/target.glb","cage":"input/cage.glb","uv_set":0,"uv_tile":[0,0],"pivot":[0,0,0],"bake_maps":["curvature","thickness","ids"],"decal":"input/overlay.png","texture_size":512}
```

With `low`, supply registered static GLBs in the same coordinates. Omit height. The target retains its scale and triangles. Use glTF Y-up coordinates for the new origin (default world origin). A supplied cage must match vertex order and triangle indices. Use closed geometry and check the triangle budget. The selected UV set (zero-based) becomes TEXCOORD_0. All its faces must fit one integer tile, whose lower-left offset in Blender UV space is subtracted. The optional straight RGBA decal overlays base color in those UVs at texture_size.

Read projection.json for original target parts, missed pixels, texels per unit and the largest ratio of principal stretches. Overlap counts are sampled strictly inside triangles at texel centres, so subpixel overlaps can escape detection. The exported mesh has one baked material. ids.png stores one-based target material slot bytes, with names in the report. Curvature estimates signed change in target vertex normals along edges, mapped through atan after scaling by the longest bounding dimension (flat ≈ 128). Thickness measures an inward ray at each target face centre divided by that same dimension, with zero for misses. Both estimates are constant per triangle. Coarse triangles and split normals limit accuracy.
