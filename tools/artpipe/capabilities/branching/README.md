# branching

Grow trees, conifers, bushes and guided vines with full or bare crowns, separate branches, replaceable foliage and distant masks.

Choose a plant shape and use metres, +Y up. Attach `targets` to extend shoots toward chosen points. Check `plant.json` for wind pivots and parent nodes. Solid branches can overlap at pivots. For distant coverage inspect both views in `distance.png` or set `min_iou` to gate the more divergent silhouette.

Set `foliage` to use crossed alpha cards in place of solid clusters. Keep seed and shape settings to retain branch geometry and pivots when swapping leaves. Use `lod` with `preserve_materials: ["foliage"]` before baking distant views with `impostor`. For kit use, retain a named `piece` and the latest `kit` index.

## Review

Inspect distal leaves and thin shoots at the intended pixel size. Check that guides have no doubled-back sections.

Run `./art describe branching --full` for fields, defaults, outputs and requirements.
