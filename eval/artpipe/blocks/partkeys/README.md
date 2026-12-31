# Part figure keys

Run `python eval/artpipe/blocks/partkeys/build.py --preview` in the Artpipe Python environment for eight 640×640 development cases, or omit `--preview` for 60 development cases and 30 holdouts (holdout adult, cat and armoured robot use distinct geometry variants). Pass `--verify-only` to check existing keys, `--case tall_adult_00` for one case, or `--republish` to rebuild masks/images from saved passes. Standalone `verify.py` validates case folders and optionally checks rig parents against `--trees part_trees.json`. Default output is `data/artpipe/validation/part_figures` in the primary checkout; completed verified cases resume automatically. CPU Cycles renders use the shared headless Blender session, and stylized looks reuse layer-subjects stylization.

Each case folder contains:
- `source.png` (benchmark input), `blender_rgba.png` and a colour-coded visible part-ID preview.
- `figure.blend` (bone-parented meshes, camera and lighting).
- `parts.json` with binary full and visible PNG masks per piece (camera pixel centres, top-left origin, anatomical sides). Pieces under 16 isolated pixels or 3 px narrowest width are flagged too small; pieces with under 10% visible area are flagged hidden. Full masks include occluded geometry and joint overlaps.
- `geometry_passes.npz` and `rig.json`: verifier evidence combining cropped isolated depth planes, a separate ray-cast full-scene ID image and pose-bone parent links. Occlusion rows record `[front, rear, pixels]`; pairwise depth rows record `[a, b, a_nearer_px, b_nearer_px, tied_px]` over full overlaps (both directions can occur at different pixels). The verifier checks every mask pixel, area and occlusion count against saved passes; its canary (small verification check) plants five faults in unpublished copies and must reject all five.

Models are original CC0 procedural articulated figures (root body holds torso and clothing; limbs reconstruct as unions of pieces; pupils, highlights and held props keep their own pixels). Treat them as controlled geometry fixtures alongside separate real-art review.
