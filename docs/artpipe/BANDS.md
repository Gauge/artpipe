---
audience: caller
covers: [tools/artpipe/band_build.py, tools/artpipe/band_edges.py, tools/artpipe/band_detail.py, tools/artpipe/band_surface.py, tools/artpipe/band_hardware.py, tools/artpipe/band_bind.py, tools/artpipe/band_back.py]
verified: 4f35f1ff
---
# Bands from the registered drawings
Read when: measuring or building 3D belts and straps from registered six-step drawings

Part of [one character in six steps](SIX-STEPS.md) and [object shapes](SIX-SHAPES.md). Run the measurement first. It reads the four dressed drawings, their camera, the part labels and `2-layers/step.json` for staged band rows. It never loads a body in this mode.

```sh
python tools/artpipe/band_build.py "$ROOT" "$OUT" --measure-only
```

ROOT is a six-step folder. OUT is a fresh trial directory. Use --sheet for a different folder with view_000.png, view_090.png, view_180.png, view_270.png and camera.json. Use --labels to replace 2-layers/_work/00-dressed/labels. The label directory has a subdirectory per view with white-on-black part masks at the resolution of the drawings.

The reader uses the median and spread of each label to filter paired edges. It measures normal widths through the outlines, meets the two fitted diagonals at their intersection, and follows a long hanging end while the edges remain visible. Missing views are expected. In measures.json, A descends from picture left, B from picture right. Edge scores are median changes in brightness on the weaker of the two rails. A close tie goes into open. If a bow is indicated, draw its knot, loops and ends together with item_draw at the recorded point.

To make the objects, provide `4-model/model.npz`, `4-model/camera.json` and a rig (`5-rig/rig.glb`, falling back to `4-model/model.glb` when `5-rig/rig.glb` is absent). List the fitted garments from inside to outside.

```sh
python tools/artpipe/band_build.py "$ROOT" "$OUT" \
  --support "$ROOT/6-objects/trousers/object.glb" \
  --support "$ROOT/6-objects/tunic/object.glb"
```

The builder reads `form: band` rows from the `layers` array in `2-layers/step.json`. A row with `crossed: true` or `trunk: false` denotes a pair of diagonals; without staged band rows, it infers bands from the labels. List the `layers` array outermost first; the builder reverses the band rows to work from the skin outwards. Each object directory receives line.json, strip.png and object.glb. The coordinates are metres at rest. Rebuild after any change in support or rig. Inspect the crossings, arm clearance and the handoff between layers before promoting. The method assumes a common upright rig, straight-on registered drawings and enough unoccluded leather or cloth to measure. A drawing of a narrow belt behind a coat may yield only the visible front and its buckle.
