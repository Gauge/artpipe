---
audience: caller
covers: [tools/artpipe/workbench/oneshot.py, tools/artpipe/workbench/oneshot_score.py, tools/artpipe/workbench/oneshot_correct.py, tools/artpipe/workbench/oneshot_fuse.py, tools/artpipe/workbench/oneshot_guide.py]
verified: unverified
---
# Compare and correct one-shot meshes

Read when: selecting or combining generated meshes.

Use `tools/artpipe/workbench/oneshot.py` on CPU with static GLB, OBJ, PLY or STL triangle meshes. Keep referenced materials and textures beside them. Write to separate output directories. `accepted` means the correction or fusion cleared its checks. Inspect any mesh marked `review`.

- **Prepare inputs and compare tries.** For a single-image draft, try a raised three-quarter view with even lighting and a plain background. Keep the full object visible and frame it tightly. Inspect curved surfaces for flattening when reconstructing from level views. Generate several tries with different seeds and use `choose` with the same reference cutout to compare them.
- **Score and choose:** Compare all meshes against one cutout with foreground alpha and background. Lowest score ranks first. Geometry scoring is independent of texture opacity. Open edges and thin areas are diagnostics. An optional NPZ `--depth` has H×W `depth` increasing away from camera, or H×W×3 `normals` in right/up/toward-camera order. Use the chosen path from `choice.json`. Agreement after alignment cannot rule out a shared error.
- **Correct:** Supply calibrated named reference views with transparent backgrounds and at least two non-parallel directions. Measured bounds or `--sizes-mm X,Y,Z` in glTF axes allow bounded per-axis fitting. A trade-off between views must clear checks against the uniform fit too. Y-axis rounding requires axial and side evidence. `--round` requests a trial. Inspect source strain, scale ratios and rejected views.
- **Colour:** `corrected_geo.glb` keeps supported source colour, UVs and materials. Projection exports a separate result with replacement materials and needs xatlas or Blender for UVs. Use `--no-colour` to skip it. Transparent source materials skip projection.
- **Fuse:** Give at least two closed meshes, each tied to a named reference view of the same object. `best_angle` favours directly seen surfaces, `median` combines distance fields, and `carved` clips the blend to silhouettes. Fusion remeshes and drops appearance. Enclosed cavity walls are kept. Grid size is 24–192. Thin walls, narrow openings and small parts may be unresolved. Use correction for open surfaces. Check flags for changed outlines, visible holes, topology and resolution against the best registered input.
- **Guide:** Use the chosen mesh with its matching agreement map. Mesh vertices give outer bounds. Sampled sections may miss detail. An optional known size scales the longest extent uniformly. Check dimensions against the reference.
