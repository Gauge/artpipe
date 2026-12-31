---
audience: caller
covers: [eval/artpipe/refset/posekit.py, workflows/artpipe/refset/posechains.json, tools/artpipe/pose_edits.py]
verified: 849f31f9f
---
# Reference sets: poses from the approved front
Read when: generating A-pose, T-pose, hand close-ups or expressions from an approved front.

Generated poses often have hand, shoulder or expression faults; inspect candidates before accepting.

## Pose library chains

`eval/artpipe/refset/posekit.py` generates Artpipe jobs using prompts in `workflows/artpipe/refset/posechains.json` and character facts in `--detail`. Run `skeleton` with the ComfyUI venv Python (DWPose needs `onnxruntime`) and `gate` with `ARTPIPE_HOME` set to the model installation.

```sh
python eval/artpipe/refset/posekit.py skeleton FRONT.png --pose apose --out pose_apose.json
python eval/artpipe/refset/posekit.py chain apose --front FRONT.png --pose pose_apose.json \
    --seeds 41 42 43 --detail "$(cat detail.txt)" --out job_a.json
./art plan job_a.json --save posekit-a && ./art run data/artpipe/jobs/posekit-a.json --priority 1
python eval/artpipe/refset/posekit.py gate --refset BUILD/refset.json --pose pose_apose.json \
    --source FRONT.png --out gate_a CAND.png...
```

`skeleton` keeps DWPose shoulders, head and legs and adds straight arms (45° down for `apose`, level for `tpose`, padding width to a multiple of 16 when needed). `JOB.posekit.json` records each seed's final step for gating.

Arm pose chain (keeps front pixels, pastes only new arm skin): `wide` (T-pose `canvas` pad) → `pose-sN` (Qwen-Image-Edit with skeleton, `figure_scale: 1`) → `paste-sN` (`repose` corridor paste + masks `hole`, `junction`, `hand_l/r`, `arm_l/r`, `zone`) → `fill-sN` and `junc-sN` (Qwen crop edits) → `handl-sN`/`handr-sN` (Klein crop edits with `keep_backdrop` and `match_edge`) → `clean-sN` (`cleanup` inside `zone`).

Hand close-ups crop 0.153 figure heights to 1024 px (`canvas`), restore unmasked with Qwen, and flatten backdrop. Expressions crop 1.6 head heights to 1024 px, restore neutral with Qwen, then run unmasked Qwen edits per expression.

## Processor `edit` options used (`./art describe edit`)

- `repose` (`from`, `keypoints`, `source_keypoints`, `limb_width`, `hand_length`, `hand_radius`, `junction`, `mirror`, `align`): pastes limbs from a pose edit onto input pixels (`mirror` `l`/`r` reflects across shoulders).
- `canvas` (`box|mask`, `context`, `square`, `size`, `fill`): crops, pads and resizes.
- `cleanup` (`flatten`, `islands`, `halo`, `backdrop`, `mask`): flattens backdrop, removes specks > 3 px away, inpaints pale rims.
- Crop edits (`crop_context`): `keep_backdrop`, `match_edge` (CIELAB boundary match), `ramp` (linear feather).

## Gate and limits

`gate` runs the refset gate, pose agreement, and advisory `hand_outline` (`--hair-hue` excludes dark hair; blocking only with `--blocking hand_outline|all`, meaningful only at full-figure scale).

- **Hands:** full-figure passes often miscount fingers; close-up restores still need selection.
- **T-pose:** level arms can render thin/low and pass the gate; inspect visually.
- **Hair & expressions:** filling vacated arms can blunt long hair; neutral restores keep source face marks unless named in `--detail`.

Back to [REFSET.md](REFSET.md).
