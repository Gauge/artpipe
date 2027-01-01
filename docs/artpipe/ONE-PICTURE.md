---
audience: caller
covers: [tools/artpipe/workbench/frompicture.py, tools/artpipe/workbench/likeness.py, tools/artpipe/workbench/patches.py, tools/artpipe/workbench/unwrap.py, tools/artpipe/workbench/fit_check.py, tools/artpipe/workbench/thin_check.py, tools/artpipe/workbench/repeat_check.py]
verified: unverified
---
# Build from one to three photographs

Read when: working with few photos.

Use `reconstruct` for a rough single-photo mesh. Anchor scale with a known size when it matters and check it separately. For aligned cutouts from two or more sides, see [the multi-view mesh inputs](kinds/mesh.md). Use [a registered sheet](3D-FROM-PICTURE.md) when camera poses, measurements or the source of projected colour need to be tracked.

Unseen sides are guessed and may repeat the front. Inspect the model from all sides for repeated features, such as a second nose on the back.

Use `check3d` in `fit` mode to compare shape. The check can mistake a nearby shadow or a neighbouring edge for the object's border and can miss thin parts and small offsets at seams. Inspect the comparison image at full size before accepting a pass. Use `finish3d` in `photos` mode to continue colour on an existing mesh from one to three registered views. Inspect its source maps. Repeated patterns and hidden sides need independent witnesses.
