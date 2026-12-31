# secmotion

Bake two-bone IK, foot locks, spring chains and settling into reusable 2D clips.

Read when: baking analytic 2D two-bone IK, stance foot locks, damped angular spring chains and overshoot settling into a looping or one-shot clip on CPU.

## Usage

Supply `input` (rig/clip JSON) or an inline `bones` hierarchy, plus optional `ik_chains`, `foot_locks`, `springs` and `settling`. When `loop: true`, dynamics pre-roll across `warmup_cycles` (default `3`) with `substeps` (default `4`) for seamless wraps.

```sh
./art plan '{"goal":"secmotion","count":16,"fps":24,"bones":[{"name":"root","at":[128,104],"length":28,"angle":90,"keys":[{"frame":0,"y":0},{"frame":8,"y":10}]},{"name":"thigh","parent":"root","at":[28,0],"length":44,"angle":20},{"name":"shin","parent":"thigh","at":[44,0],"length":44,"angle":-20}],"ik_chains":[{"name":"leg","upper":"thigh","lower":"shin","bend":1,"target_keys":[{"frame":0,"x":110,"y":210},{"frame":8,"x":146,"y":210}]}],"foot_locks":[{"name":"stance","chain":"leg","ground_y":210,"lock_frames":[[0,7]],"blend_frames":2}]}' --save walk-ik
./art doctor --job walk-ik
```

Set optional `max_foot_skate_px` and `max_loop_seam_px` acceptance gates. Writes `clip.json` (with `animate`-compatible keyframes), `preview.png` and `preview.webp`.

## Review

Play preview.webp at 1x speed and inspect preview.png for knee flips, foot skate during locks, spring lag and loop wrap.

Run `./art describe secmotion --full` for fields, defaults, outputs and requirements.
