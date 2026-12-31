# charrig

Give a bare figure in the shared base layout its whole rig: body, fingers, jaw, eyes, lids, brows and mouth, proven in poses and a short film.

Read when: rigging a bare figure in the shared base (`hm08`) layout with 53 rest bones, corrective shapes, VRM face shapes, pose renders and a review film.

## Rig a base figure

Pass a GLB in the shared `hm08` point order and UVs (53 zero-rotation rest bones; named meshes `skin`, `eye_l`, `eye_r`, `teeth_up`, `teeth_low`, `tongue`) in `input`, plus optional `camera` (`camera.json` from `1-sheet`). Runs on the processor; `film: true` (default) requires `ffmpeg`.

```sh
./art plan '{"steps":[{"id":"rig","kind":"charrig","input":"@RUN:base/model.glb","camera":"1-sheet/camera.json","film":true}]}' --save rig-char
```

- **Deformation and face shapes:** refits joint weights for deep bends, adds corrective shapes for shoulders, elbows, hips, knees and belly (driven in the `check` clip and documented under `extras.correctives` on `skin`), adds forearm/upper-arm/thigh twist helpers, and closes fingers to the figure's own palm. Exports VRM bone names and 27 face shapes (`blinkLeft`, `browUp`, `jawOpen`, `aa`, `oh`, etc.). Use either the `jaw` bone or `jawOpen`, never both together.
- **Teeth, poses and review:** nudges teeth/tongue inward only if visible through closed lips (`teeth_closer_percent` in `rig.json`) and records squat/step hip limit (`hip_limit_degrees`) and faults (open blink, visible rest teeth, parted smile lips) in `rig.json`. Inspect `poses.png`, `faces.png` and `film.mp4`. For a smoother final silhouette after dressing, run `python tools/artpipe/finer_skin.py dressed.glb dressed_fine.glb --model model.npz`.

## Review

Look at the shoulder with raised arms, the front of the hip in squat and bow, and the open mouth in the film. Toes bend together. Crossing surfaces that remain in fist and squat are soft parts pressed together.

Run `./art describe charrig --full` for fields, defaults, outputs and requirements.
