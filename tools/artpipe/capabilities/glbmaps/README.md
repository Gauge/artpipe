# glbmaps

Take the texture maps out of a GLB as PNG files, or put edited maps back into it.

To extract, pass `input` and choose a material. Read `maps.json` for names, sizes and slots represented by flat colours. The extraction produces a copy as `model.glb`.

Give one or more edited map files to replace or add those slots. Keep their texture-coordinate layout. A different resolution is fine. Mesh, skin, clips and materials outside the selection are retained. The mesh needs texture coordinates to add a missing map. Use a readable image format; KTX2 source textures are unsupported here.

## Review

Render the result from several sides and check the UV seams.

Run `./art describe glbmaps --full` for fields, defaults, outputs and requirements.
