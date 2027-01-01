---
audience: caller
covers: [tools/artpipe/workbench/separate.py, tools/artpipe/workbench/complete.py, tools/artpipe/workbench/uncover.py]
verified: unverified
---
# Check split and fill proposals

Read when: reviewing named patches, choosing which openings to close or checking a fill.

Plan the split and fill operations in [Split a model and fill hidden surfaces](PARTS-3D.md). Start with a static triangle GLB, distinct mesh names and opaque materials. For a skin or animation, export the intended pose as a static model. Transparent or masked material needs a different way to determine which surface is visible.

- Read the red patches in `proposal.png` before cutting. A completely unseen shell can have a suggested name and still be unsure. The default gives unsure patches their own part. Use `changes` to assign one of them. Run `propose` again after changing the source model, selected nodes, names or phrases, cameras, engine, border or doubt.
- A name by itself is accepted for `parts`, `nodes`, `words` on a part, and `without` on a fill order. Use a list when naming several. Names on a fill order are the stored mesh names shown in the proposal.
- Replan `complete3d` in `propose` mode after changing the model, selected or removed parts, cut regions or widening. Review the new hole numbers before filling. A cut that runs into an existing opening leaves it open by default. An open edge chain that cannot be traced into a rim is counted in `untraced_open_edges`.
- A generated cap or sleeve must attach along its ordered rim with consistent winding. Review the result from both sides. Retained surfaces can touch or intersect away from the rim, and a successful rim check does not certify those intersections or the silhouette.
- A supplied flat picture is used on one filled hole with enough visible rim to match the colour. Keep adjacent parts in the scene to account for what they still hide when repainting. The fill report and verifier order list authorized geometry and colour changes.
