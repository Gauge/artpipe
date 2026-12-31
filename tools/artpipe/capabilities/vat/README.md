# vat

Encode a static GLB sequence as linear RGB16 position and normal textures.

Supply static baked binary glTF frames in metres with matching nodes, vertices, triangles and winding. Use stable `_ID` attributes to detect vertex permutations. `lookup.glb` flattens geometry and replaces materials.

Sample the position and normal textures as linear data with nearest sampling and no mipmaps. Use the lookup attribute `_VAT_UV` plus frame / frames along the vertical coordinate from the top left. Decode with the bounds and layout in `vat.json`. Use `exchange` for geometry-only caches and verify reopened frames in `exchange.json` before delivery.

## Review

Inspect against source frames at fps with linear data sampling and no texture compression.

Run `./art describe vat --full` for fields, defaults, outputs and requirements.
