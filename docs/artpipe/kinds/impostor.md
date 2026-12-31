---
audience: caller
covers: [tools/artpipe/impostor*.py]
verified: 4f35f1ff4
---
# impostor: a flat stand-in for a distant model
Read when: baking a 3D model to view-dependent billboards

Fields and defaults: `./art describe impostor`.

Run `./art run workflows/artpipe/impostor.json` to make a procedural GLB and bake all five maps with CPU Cycles.
For a self-contained asset, use `./art make impostor '{"input":"input/prop.glb","mode":"full","grid":8,"size":128}'`.
Use `"mode":"hemi"` (default) above the horizon, `"full"` for underside views, or `"cylindrical"` for one wrapping strip around +Y.
The octahedral layout has `grid` rows and columns. A strip has `grid` columns. Frame 1 of the GLB is sampled.
Each `size`-pixel square includes `padding` on every edge. Increase `samples` for thin details.
`passes` defaults to `["albedo","normal","depth"]`. Add `"orm"` for source occlusion (white if absent), roughness and metallic, or `"emissive"` for emission clipped to SDR.
Use `@lod/albedo.png` after a step named `lod`. All PNGs use straight coverage alpha. Load albedo and emissive as sRGB and other maps as linear data.
Decode view normals as `normalize(2 * RGB - 1)` with +Y up and +Z toward the camera. Depth R spans the sphere diameter from near (0) to far (1).
`impostor.json` records top-left cells, view directions, a bounding sphere and a bottom-center pivot in glTF coordinates.
Place a unit XY quad at the sphere center and scale uniformly by twice the radius. For pivot-relative placement subtract `pivot` from the center. Use linear filtering without mipmaps and check silhouettes, pole transitions and alpha cutoff at the intended LOD distance.
