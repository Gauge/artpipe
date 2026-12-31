---
audience: caller
covers: [tools/artpipe/mesh_quality.py, tools/artpipe/mesh_scene.py, tools/artpipe/mesh_plate.py, tools/artpipe/mesh_subject.py, tools/artpipe/mesh_views.py]
verified: 573d3c586
---
# mesh: a three-dimensional model from a picture
Read when: reconstructing a mesh or diagnosing a reconstruction failure

Start from words with the `model` goal or from a picture with `reconstruct`. Use `./art describe mesh --full` for fields and `./art doctor --job JOB` for dependencies and fit. The shape model runs in ComfyUI and Blender finishes the decoded surface. A single isolated three-quarter cutout works well. Inspect `subject.png` for what the shape model sees. Transparent sources keep their cutout. For opaque images Artpipe tries to separate the subject first.

For two to four views, replace `input` with `front` and one or more of `left`, `right` and `back`. This selects Pixal3D with a DINOv3 encoder. Check their terms with `./art models`. In `left` the figure looks left in the picture. Use aligned cutouts or pure black backgrounds, equal canvases, one pose and consistent scale. Cut out dark figures first. Keep heights within 8% and ground lines within 4% of front height. Use [objectviews](../../../tools/artpipe/capabilities/objectviews/README.md) to align the crops. Compare `view_iou` in `mesh.json` for outline overlap across views.

```sh
./art plan '{"goal":"reconstruct","input":"input/prop.png","seed":17,"material":"clay"}' --save prop-mesh
./art doctor --job prop-mesh
./art install --dry-run --job prop-mesh
```

## Check shape before colour

Generate several `material: "clay"` candidates with pinned seeds. Inspect the front, head and side, then request colour on the selected seed. All unseen sides are inferred. Thin netting may become solid without a warning. Ink hatching can produce a plate. For supported cutouts the plate check can retry twice, with softened lines when possible. The colour pass still uses the sharp image. Check `tries`, `kept_try` and `warnings`. Visible bases can belong to the object.

Inspect texture even when the report is clear. Colour can shift or disappear from dark areas or mix light with paint. Use [retexture](../../../tools/artpipe/capabilities/retexture/README.md) without a prompt for six unlit views in `preview.png`. If the shape is sound, use a prompt and a local mask to restore colour. For a model with one base-colour texture an all-white mask matching its size selects the full surface. Compare all six views again for altered details, patches or seams.

## Geometry, memory and recovery

At `resolution: 1024` the finer repair grid retains more detail, with greater finishing time and system memory use. `faces` sets a reduction target. If the reduction cannot reach it without damage or stalls, Artpipe keeps the last sound mesh. Read `target_triangles`, `target_met` and `target_miss_codes` in `mesh.json`. Set `glbcheck.max_triangles` on a separate check for a hard cap. See [media health limits](../CHECKS.md#media-health). Small fragments or collapsed islands can be lost. Inspect ornaments and thin gaps, and inspect wall thickness if `MESH_VOLUME` warns.

Set `allow_open: true` to preserve intentional boundaries without automatic solid filling. `remesh: true` forces solid repair and can close narrow gaps. The open path imports the entire decoded surface. Allow 16 GiB of free system memory for it at `resolution: 512` and 52 GiB at 1024, against 5 and 8 GiB otherwise. Check `finishing_ram_mib` and `finishing_seconds` in plan or doctor. A dense solid can go straight to the repair grid; inspect any softened detail. After decode, finishing releases the graphics processor and can wait for free system memory. If the wait expires, the solid path proceeds with a warning. The open path without forced remesh stops and keeps `decoded.glb`. Free memory and use the recovery command in the error. Keep the raw decode for diagnosis and use the checked mesh for texture or repair.

## Failure codes

- `MESH_TORN`, `MESH_NONMANIFOLD`, `MESH_OVERLAP`, `MESH_DEGENERATE` and `MESH_WINDING` identify open edges, excessive faces on an edge, overlapping faces, zero-area faces or reversed winding.
- `MESH_EMPTY`, `MESH_BOUNDS` and `MESH_FRAGMENTED` indicate absent usable geometry, excessive size change or loose pieces.
- `MESH_BASE_PLATE` warns that an unexplained plate remains. Try another seed or a softly shaded source.

Use [dirsprite](dirsprite.md) to inspect from several angles, [meshprep](meshprep.md) for a delivery budget, [rig](rig.md) for joints and [glbcheck](glbcheck.md) for the output check. Review rejected stages and check any bake’s `rear.png` and `projection.json`.
