# Part figure keys

Run `python eval/artpipe/blocks/partkeys/build.py --preview` with the Artpipe
Python environment for eight 640 × 640 examples. Omit `--preview` for 60
development cases and 30 holdouts. The eight-case preview uses development models. The holdout adult, cat and armoured robot
each have their own geometry variants. Use `--verify-only` to check existing
keys or `--case tall_adult_00` to select one case. The standalone `verify.py`
accepts case folders and can also check their actual rig parents against the
partcut tree from `--trees part_trees.json`. Use `--republish` to rebuild masks and
images from a case's saved passes. The default output is `data/artpipe/validation/part_figures` in the
primary checkout. A case resumes after its checks pass. CPU Cycles beauty
renders use the shared headless Blender session. The drawn looks use the
existing layer-subjects stylization.

A case directory contains the following files.

- `source.png` for the benchmark input, the original `blender_rgba.png` and a
  colour-coded preview of visible part IDs.
- `figure.blend` with bone-parented meshes, camera and lighting.
- `parts.json` with a full and a visible PNG mask for each independently
  authored piece. Masks are binary and use camera pixel centres. A part smaller
  than 16 isolated pixels or 3 pixels across its narrower bounding-box dimension
  is marked too small. A part with under 10% of its full area showing is marked
  hidden. The full mask contains its hidden projected geometry, including joint
  overlaps. Coordinates are top-left-origin pixels. The side is anatomical.
- `geometry_passes.npz` and `rig.json`, the evidence used by the verifier.
  Isolated depth planes (cropped, with infinite misses) and a separately
  ray-cast full-scene ID image give two measurements of the geometry.
  The pose bones supply joint and parent references. The occlusion rows report
  `[front, rear, pixels]` for the visible front part over any isolated rear part.
  The pairwise depth rows give `[a, b, a_nearer_px, b_nearer_px, tied_px]`
  over the full overlap, including overlap hidden behind a third piece.
  Opposite directions can occur between the same two objects at different pixels.
  The verifier compares every exported mask pixel and recounts both area and
  occlusion from the saved passes. The canary plants five faults in unpublished
  copies and must reject them.

The source models are original CC0 procedural figures built as articulated
pieces. Human clothing, hair and overall build differ across the adult models.
The realistic look uses physical materials and lighting on stylized meshes.
Treat these as controlled geometry fixtures when comparing to the separate real
art review. The root body holds the torso and its clothing. Canonical limb
aggregates such as an arm at the `limbs` depth can be reconstructed as unions
of their pieces. Pupils, highlights and the held prop have their own pixels.
