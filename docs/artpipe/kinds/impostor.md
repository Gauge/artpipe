---
audience: caller
covers: [tools/artpipe/impostor*.py]
verified: 573d3c586
---
# impostor: a flat stand-in for a distant model
Read when: baking a model to view-dependent billboards

Supply a self-contained binary glTF file (`.glb`) with embedded buffers and textures. Blender samples the first pose. Use `./art describe impostor --full` for fields.

```sh
./art make impostor '{"input":"input/prop.glb","mode":"full","grid":8,"size":128}'
```

Use `hemi` above the horizon, `full` for underside views, or `cylindrical` for one strip around +Y. Octahedral bakes have `grid` rows and columns. Each tile reserves `padding`. The colour, normal and depth maps share one layout. Add `orm` for occlusion/roughness/metallic and `emissive` for emission. Interpret colour and emission as standard colour, other maps as linear data and alpha as straight coverage.

Decode normals with `normalize(2 * RGB - 1)`, +Y up and +Z toward the view. Depth’s red channel runs from zero near to one far across the sphere diameter. Read view directions, tile locations, radius, centre and pivot in `impostor.json`. Put a square billboard at the centre and scale it to twice the radius. Subtract the pivot for pivot-relative placement. Use linear filtering without mipmaps and inspect the silhouette, poles and alpha cutoff at the switch distance.
