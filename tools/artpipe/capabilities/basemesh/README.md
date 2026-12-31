# basemesh

Fit one closed mesh with the figure's own face to drawings of its bald, plain base from four or more sides.

Results vary from one input to the next. Look at each one before you use it.

Read when: fitting a closed 3D base body (`model.glb`, `model.npz`, `skin.png`) to four or more transparent views of a bald adult figure.

## Fit a base mesh

Adults only (`age` 18–120). `trunk: "own"` only; short/big-headed figures with `trunk: "block"` are refused. Supply `front`, `left` (facing image-left), `back`, `right` (facing image-right), `camera` (`camera.json`), `words` and `age`. Runs on the processor (MediaPipe does not require ComfyUI).

```sh
./art plan '{"steps":[{"id":"base","kind":"basemesh","front":"3-base/cut_000.png","left":"3-base/cut_090.png","back":"3-base/cut_180.png","right":"3-base/cut_270.png","camera":"1-sheet/camera.json","words":"A tall adult of forty","age":40}]}' --save fit-base
```

- **Topology:** produces the shared 13,380-point closed skin plus separate `eye_l`, `eye_r`, `teeth_up`, `teeth_low`, `tongue` and 53 joints/weights in metres (+Y up, +Z front).
- **Views, depth and skin:** `front` decides the face and symmetry; diagonal views (`front_left`/`right`, `back_left`/`right`) add depth and enlarged `head_*` views refine brows and scars. Pass `clothes_left`/`right` so tight garments set chest/belly depth (`side_090/270.png`). Pass `sheet_front/left/back/right` plus `clothes_front/back` so `camera.json` fits one shared lens (bare-view cameras move under `base_views`) and skin stops cleanly at cuffs and collars.
- **Partial rebuild (`body`):** pass an earlier `model.glb` (with sibling `model.npz`) to keep the body point-for-point (`body_parts: "all"` default keeps fitted clothes valid; `"limbs"` refits trunk, shoulders and upper arms) while regenerating head, neck and hands.
- **Checks and failures:** inspect `sheet.png`, `head.png` and `check.json`. Views off by > 6% or 45 px are listed under `left_out` in `step.json` for regeneration; if both sides fail, the step stops.

## Review

Compare the head from all sides with the drawings, then hands, feet and shoulders. Values that miss their limit are printed at the end of the run.

Run `./art describe basemesh --full` for fields, defaults, outputs and requirements.
