# charfit

Fit a pre-aligned garment to a rigged GLB and export skinned variations.

Results vary from one input to the next. Look at each one before you use it.

Read when: skinning a pre-aligned unskinned garment GLB onto a rigged character GLB and exporting fitted variations (`fitted.glb`, `styleN.glb`, `fit.json`).

## Fit a garment to a rig

Pass a rigged character GLB in `input` and an unskinned garment GLB in the same rest frame in `garment` (set `body` when the rig has multiple skinned meshes). Run `./art run workflows/artpipe/charfit.json` for a procedural example.

```sh
./art plan '{"steps":[{"id":"fit","kind":"charfit","input":"input/rigged.glb","garment":"input/vest.glb","body":"Body","clearance":0.004,"allow_open":true,"mask_distance":0}]}' --save fit-vest
```

- **Binding and clearance:** transfers normalized weights from nearest body faces (`max_influences` 1–8, default 4). For a close shell, use `clearance: 0.004` (metres along body normal) and `allow_open: true` (permits open hems/seams).
- **Body masking:** omit `mask_distance` to keep all body faces; `0` hides intersecting body faces; positive values hide faces within that distance in metres (rest shape only — check hems during motion and morphs).
- **Morphs and styles:** pass `transfer_morphs: ["Expand"]` to transfer body morph targets before masking. `styles` exports `style1.glb` onward with optional `sockets` (`{Node: Joint}`), `morphs` (`{Target: 0..1}`) and linear RGB `color`. Inspect surface distances and intersection counts in `fit.json`.

## Review

Inspect seams, socket placement and deformation on the intended skeleton.

Run `./art describe charfit --full` for fields, defaults, outputs and requirements.

## Known issues

- Wide, rigid or thick garments can still intersect the body or nearby layers at rest and at full morph weight; inspect intersection counts in fit.json.
- Transferred expansion morphs can balloon loose garments or separate seams at extreme weights.
