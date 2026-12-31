---
audience: caller
covers: [eval/artpipe/refset/posekit.py, workflows/artpipe/refset/posechains.json, tools/artpipe/pose_edits.py]
verified: 4f35f1ff
---
# Reference sets: poses from the approved front
Read when: adding poses to an approved front

Generated poses often have hand, shoulder or expression faults; inspect candidates before accepting.

## Pose library chains from the approved front

`eval/artpipe/refset/posekit.py` writes Artpipe jobs for A-pose and T-pose fronts, hand close-ups
and expressions derived from one approved front. Prompts live in
`workflows/artpipe/refset/posechains.json`; pass character facts in `--detail`. Run `skeleton` with
the ComfyUI venv Python (DWPose needs `onnxruntime`) and `gate` with `ARTPIPE_HOME` set to the
installation holding the models.

```sh
python eval/artpipe/refset/posekit.py skeleton FRONT.png --pose apose --out pose_apose.json
python eval/artpipe/refset/posekit.py chain apose --front FRONT.png --pose pose_apose.json \
    --seeds 41 42 43 --detail "$(cat detail.txt)" --out job_a.json
./art plan job_a.json --save posekit-a && ./art run data/artpipe/jobs/posekit-a.json --priority 1
python eval/artpipe/refset/posekit.py gate --refset BUILD/refset.json --pose pose_apose.json \
    --source FRONT.png --out gate_a CAND.png...
```

`skeleton` takes DWPose shoulders, head and legs from the front and adds straight arms (45° down for
`apose`, level for `tpose`, widening the canvas to a multiple of 16 when level arms need room).
`JOB.posekit.json` names each seed's final step and source for gating.

Arm pose chain (keeps front pixels, pastes only new arm skin):

| Step | What it does |
|---|---|
| `wide` (T only) | `canvas` pads the front with its backdrop colour |
| `pose-sN` | Qwen-Image-Edit pose edit of the whole front with skeleton (`figure_scale` 1) |
| `paste-sN` | `repose`: pastes arm skin from the pose edit inside an arm corridor; writes `hole`, `junction`, `hand_l`, `hand_r`, `arm_l`, `arm_r`, `zone` masks |
| `fill-sN` | Qwen crop edit of `@paste-sN/hole`: fills vacated old arm area |
| `junc-sN` | Qwen crop edit of `@paste-sN/junction`: shoulders and underarms |
| `handl-sN`, `handr-sN` | Klein crop edits of each hand mask with `keep_backdrop` and `match_edge` |
| `clean-sN` | `cleanup` inside `@paste-sN/zone`: flattens backdrop, drops detached specks and pale rims |

Hand close-ups crop 0.153 figure heights around each hand to 1024 px (`canvas`), run an unmasked
Qwen restore and flatten the backdrop. Expressions crop head and shoulders (1.6 head heights, ending
just below the shoulders) to 1024 px, restore a neutral take with Qwen, then run unmasked Qwen edits
for each expression.

## `edit` options used by the chains

CPU unless noted (`./art describe edit`):

- `repose` `{from, keypoints, source_keypoints, limb_width, hand_length, hand_radius, junction, mirror, align}`:
  pastes limbs from a pose edit onto the input's pixels (`mirror` `l` or `r` reflects the other arm
  about the shoulders' midpoint). Old limbs are located from colour sampled along the source
  shoulder-elbow-wrist lines (handles skin tones, sleeves and gloves).
- `canvas` `{box | mask, context, square, size, fill}`: crops, pads and resizes.
- `cleanup` `{flatten, islands, halo, backdrop, mask}`: flattens near-backdrop pixels, drops
  detached specks (> 3 px from a larger shape), and inpaints pale rims up to `halo` px wide between
  backdrop and bare skin.
- On crop edits (`crop_context`): `keep_backdrop` restores flat backdrop inside the mask,
  `match_edge` shifts CIELAB colour to match the mask boundary, and `ramp` feathers the paste linearly.

## Gate and limits

`gate` checks each candidate with the refset gate against the requested skeleton, then pose
agreement and `hand_outline` (`--hair-hue` excludes dark hair of that hue). `hand_outline` is
meaningful only at full-figure scale and is advisory (`agree_advisory`, blocking only with
`--blocking hand_outline` or `--blocking all`) because outlined or gloved styles have dark bands by
design.

Known limits:
- **Hands:** full-figure hand passes often leave missing, stub or extra fingers; close-up restores
  fail less often but still need human selection.
- **T-pose:** level arms often render thinner and lower than the shoulders; the gate can pass takes
  that fail visual review, requiring whole-arm redraws or mirrored forearms.
- **Hair beside arms:** filling vacated arms can turn long hair strands into blunt flat slabs.
- **Expressions:** neutral restores keep marks on the source face unless named in `--detail`; blush,
  tears and expression consistency still require choosing per take.

Back to [REFSET.md](REFSET.md).
