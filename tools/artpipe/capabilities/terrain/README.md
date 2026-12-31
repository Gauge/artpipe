# terrain

Generate or erode a height field and export aligned terrain chunks, masks and a textured GLB.

Supply a height map or generate one from seeded noise. `world_size` and `height_scale` are in metres. Keep the seed, options and input maps fixed across neighbouring chunks. Chunk counts must divide `size - 1`, or `size` for a tileable field. Set `mesh_step` for resolution and supply periodic colour for a periodic field.

```sh
./art plan '{"goal":"terrain","seed":17,"size":129,"world_size":64,"height_scale":8,"chunk":[0,0,2,2],"layers":[{"id":"base"},{"id":"ledge","slope":[35,90,10]}]}' --save terrain-west
```

Layer ranges are inclusive. An optional third number fades the selection outside the range. Later matching layers cover earlier ones, with the first receiving the remainder. The masks sum to 255 per pixel. Reuse the same masks when changing only a material. For layered materials, supply matching-size albedo, normal and packed occlusion/roughness/metallic maps. They affect the terrain model; the biome preview is separate. Inspect the map outputs, neighbouring meshes and the scale and pivot in `terrain.json`.

## Review

Check erosion channels, seams, biome transitions, mesh scale and Y-up orientation.

Run `./art describe terrain --full` for fields, defaults, outputs and requirements.
