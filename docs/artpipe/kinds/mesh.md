---
audience: caller
covers: [tools/artpipe/mesh_quality.py, tools/artpipe/mesh_scene.py, tools/artpipe/mesh_plate.py, tools/artpipe/mesh_subject.py, tools/artpipe/mesh_views.py]
verified: 4f35f1ff4
---
# mesh: a 3D model from a picture
Read when: reconstructing a mesh, or reading why a mesh failed

`mesh` runs [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) in ComfyUI on one isolated three-quarter view; a transparent cutout works best. Start from words with the `model` goal, from a picture with `reconstruct`. With only a front picture, plan and result warn that the back is a guess. Fields and defaults: `./art describe mesh`.

For two to four views use `front` and at least one of `left`, `back`, `right` in place of `input`. This selects [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) with a DINOv3 encoder under its own licence. In `left` the figure looks to the left of the picture. Keep the camera axis in the middle of equal canvases with the same pose and scale. Keep heights within 8% and ground lines within 4% of front height. Use transparent cutouts or pure black grounds. Cut out dark figures first. All views share the same crop and feed both shape and colour. See `view_iou` in `mesh.json` for outline overlap by view.

Shaded views can recover a bun, strap or sleeve hidden in front. Flat drawings can lose fingers and face detail, especially if arms hang differently between views. Check the clay first. The colour pass can locate the right garments while making them too dark and turning eyes black.

```sh
./art make mesh '{"front":"input/front.png","left":"input/left.png","back":"input/back.png","right":"input/right.png","resolution":1024,"material":"clay","seed":17}'
./art run workflows/artpipe/mesh-prop.json
./art make mesh '{"input":"input/prop.png","seed":17,"material":"clay","faces":14000}'
./art make mesh '{"input":"input/sheet.png","seed":17,"allow_open":true,"material":"vertex"}'
```

- For a figure, try 2 to 4 seeds with `material:"clay"`, compare the heads and the whole and top-fifth front overlap in `mesh.json`, then rerun only the best seed with colour. Check the side view even without a flat-top warning.
- An opaque picture is cut out first. `subject.png` is what the shape model sees: the subject alone, as large as the picture allows. A picture with its own transparency is used as it is.
- Ink hatching can read as a drawing on paper: the model then builds a flat plate under or behind the subject, or only the sheet. Artpipe looks for such a plate, compares the outline with the cutout and tries again, at most twice, with softened hatching and another seed. Colours still come from the sharp picture. A base the picture shows, such as a plinth, stays.
- Thin open netting (a landing net, a fence) comes out as a solid lump, and no warning says so. Painting a black-and-white engraving can invent colours. Use `material:"clay"` there.
- Check the colours even when `mesh.json` has no warnings. Reconstruction can shift hues, lose dark outlines or drop whole colour areas on ink drawings and dark figures.
- To check all sides, run [retexture](../../../tools/artpipe/capabilities/retexture/README.md) on the GLB without a prompt. Compare its six unlit views in `preview.png` with the source picture.
- If the shape is right but the colours are wrong, try `retexture` with a prompt naming the object, main colour and accents. On a model with one base colour texture, an all-white `mask` the size of that texture selects the whole surface for repair. Repainting restores main colours but can invent extra details, alter drawn faces, streak or leave hard-edged patches. Check all six views again.
- `mesh.json` lists `tries`, `kept_try` and `warnings`. Each further try takes about as long as the first shape pass. On a 16 GB card a clay mesh takes roughly 3 to 10 minutes with one try.
- At the default resolution of 512, solid repair uses 256 cells across the longest side and targets 16,000 triangles. At `resolution:1024` it uses 512 cells and targets 64,000 triangles. An explicit `faces` still wins. The finer grid preserves finer eyelids, collars and fingers, though tiny openings can still close and hands can stay joined.
- At 1024, CPU finishing takes roughly 20 seconds to 7 minutes depending on mesh density and load (plan and doctor budget 15 to 480 seconds per model in `finishing_seconds`). Preserving openings can also take over seven minutes.
- Plan and doctor show the main memory budget for finishing as `finishing_ram_mib`. A machine with too little installed RAM cannot start the job. If that RAM is temporarily busy, finishing gives the card back, lets an idle ComfyUI that Artpipe started drop its cached models, and waits up to ten minutes after decode (4.5 GiB for files up to 96 MiB). Then solid repair proceeds with a warning in `mesh.json`. Preserving openings without forced remesh stops instead and keeps `decoded.glb`. Allow 5 GiB at resolution 512 and 8 GiB at 1024. For a dense solid (decoded file over 96 MiB) the points and triangle centres go straight to the repair grid, even if the raw surface was already clean. This saves memory but can close gaps and soften detail.
- With `allow_open:true` and no forced remesh, Blender imports the entire surface to preserve openings. Allow 16 GiB at 512 and 52 GiB at 1024 for this path.
- For smaller surfaces Blender welds and orients the decoded surface, repairs damaged solids and applies staged quadric reduction. `remesh:true` forces voxel repair. Narrow gaps can close and fine detail can soften.
- Set `allow_open:true` on `mesh` to permit intentional boundaries and disable automatic solid filling. The separate `glbcheck` step reports topology codes and supports [explicit limits](../HEALTH.md).
- With 512-cell repair, `mesh.json` records `removed_flakes`, the number of small closed fragments removed near the surface before checking the remaining pieces. A fragment must span less than 12 cells and hold less than 0.01% of the main volume. Check tiny ornaments close to the surface. `MESH_VOLUME` warns if the finished volume is under 80% of the 256-cell filling or if the estimated wall thickness (twice the volume divided by the area) is under five cells. Inspect a cross-section for hollow parts.
- `faces` is a target. Reduction removes tiny isolated shells that collapse to two coincident triangles. Each stage records the number removed in `removed_collapsed_islands` when nonzero.
- If reduction damages the surface or stops making progress, Artpipe keeps the last sound mesh. Check `target_triangles`, `target_met` and `target_miss_codes` in `mesh.json` for the budget and reason. Use `glbcheck.max_triangles` for a hard cap.
- Review `mesh.json` for stage counts, rejected stages and failure codes. PBR and vertex modes load the checked surface into a second ComfyUI pass. `decoded.glb` preserves the raw geometry.
- Use an eight-view `dirsprite` to inspect the inferred back, outlines, and seams at sprite scale. For `meshprep`, check `rear.png` and `projection.json` for missed rays, negative tangent Z and zero AO over covered UVs.

The back and the insides are guesses. Fine recesses, small openings and dial markings blur when the mesh is reduced, and the material is guessed too, so a black lamp can turn into pale metal.

## Failure codes

`MESH_TORN` open edges, `MESH_NONMANIFOLD` edges shared by more than two faces, `MESH_OVERLAP` duplicate triangles, `MESH_DEGENERATE` triangles without area, `MESH_WINDING` faces turned the wrong way, `MESH_EMPTY` no usable triangle, `MESH_BOUNDS` size changed by more than a quarter, `MESH_FRAGMENTED` too many loose pieces.

`MESH_BASE_PLATE` is a warning, not a failure: a plate the picture does not show is left after all tries. Use another `seed`, or a picture with soft shading instead of ink lines.

Next steps: [meshprep](meshprep.md) for a game budget, [rig](rig.md) for bones, [glbcheck](glbcheck.md) for the report.
