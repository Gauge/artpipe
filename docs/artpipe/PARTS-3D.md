---
audience: caller
covers: [tools/artpipe/workbench/separate.py, tools/artpipe/workbench/complete.py, tools/artpipe/workbench/parts3d.py, tools/artpipe/workbench/settle.py, tools/artpipe/workbench/regroup.py, tools/artpipe/workbench/membrane.py, tools/artpipe/workbench/regrow.py, tools/artpipe/workbench/uncover.py, tools/artpipe/workbench/donor.py, tools/artpipe/workbench/gap_picture.py]
verified: unverified
---
# Split a model and fill hidden surfaces

Read when: separating one skin or repairing an exposed surface.

Use a [static GLB](3D-STATIC-INPUTS.md).

- **Split:** Review numbered patches from `separate3d`. Apply corrections in `changes` when cutting from the proposal directory. Uncertain patches stay separate by default. Triangle-edge cuts can leave open seams.
- **Fill:** Inspect the rims proposed by `complete3d`. To clear unobserved faces already in the mesh, set `cut_out`. A `box_mm` selects only triangles wholly inside it. For known faces use `triangles` with `first` and `count`. Preserve functional openings. A fill is inferred. Review drawn or continued colour separately.

`complete3d fill` checks the draft for new crossings against matched protected triangles. If it finds one, the verdict fails and names the edited and protected parts and triangle locations in millimetres. Inspect the saved witness and draft, revise the rim or fill, then verify again. An incomplete check is reported as `not checked`. Even with a closed rim and zero detected crossings, the draft needs shape and colour review against the reference.

Both operations publish `verify.json` for `verify3d`. The verifier checks protected shape and base colour. Its shape check tests protected triangles matched within the position tolerance at their edited coordinates and permits shared boundary seams. The per-region `crossing_triangles` field counts triangles whose bounds overlap the region's box and extend beyond it. [Native marks, donors and regions](../dev/3D-BUILDERS.md#split-fill-and-verify)
