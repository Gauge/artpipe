# meshparts

Build named surfaces with independent materials or edit individual meshes in a GLB.

Use one dense triangle primitive per uniquely named node. Edit before compression or morphing. Geometry is local glTF metres, +Y up, with zero-based indices and counterclockwise faces. A replacement needs fresh texture coordinates. It retains the material and transfers skin weights from the nearest old vertex. Keep the source and check seams.

With `donor`, choose a node using `parts.NAME.from_node`. The donor contributes mesh-local positions, triangles, the first texture coordinates and region masks. It supplies no transform, materials, skin weights or morphs. Read exported region masks and `parts.json` after export, since vertex ordering can change.

## Review

Check region borders, seam continuity, transferred weights and fit from all directions.

Run `./art describe meshparts --full` for fields, defaults, outputs and requirements.
