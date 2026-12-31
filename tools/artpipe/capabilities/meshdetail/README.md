# meshdetail

Carve finer shape into a mesh from a picture of its front.

Supply the finished checked model and a front picture with the same pose and camera, preferably with unpainted clay shading. Keep `decoded.glb` for diagnosis. A raw decode with doubled sheets can tear during refinement.

Compare `resolution` and fit in doctor. Full `strength` favours the image and can erase detail it does not show. A lower strength starts from the mesh and can retain coarse facets. Check the unseen back and contacts between parts. The result has no texture. Use `retexture` for paint or `meshprep` for a delivery bake.

## Review

Turn the result next to the input mesh, the back too: are edges crisper, is anything missing that the mesh had, are there holes. It has no colours.

Run `./art describe meshdetail --full` for fields, defaults, outputs and requirements.

## Known issues

- Fine roughness of the input, such as reptile skin, gets smoother.
- Toes and shallow grooves can disappear at strength 1. For boxy things try 0.75.
- Below strength 1 the flat triangles of a light mesh stay visible on round shapes.
- A raw reconstruction with double walls gave a torn surface below full strength. Use the finished mesh, not `decoded.glb`.
- A pinhole can stay where parts touch. `meshfix` closes holes.
- Only the front picture guides the shape. The back is a guess in the same style.
