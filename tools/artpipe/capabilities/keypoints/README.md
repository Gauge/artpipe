# keypoints

Find named points with confidence: joints, hands and face of people, animal joints, and shape anchors of any subject.

Read when: detecting human joints (body, 21 hand points, 68 face points), animal joints (17 points), silhouette shape anchors (`geometry`), or per-layer `pivots`.

## Usage and engines

```sh
./art plan '{"goal":"keypoints","input":"input/figure.png"}' --save figure-joints
./art doctor --job figure-joints
```

- **`engine: "auto"` / `"dwpose"` (CPU, Apache-2.0):** runs DWPose for people and optional RTMPose AP-10K (`./art install --component rtmpose-ap10k`, required for `subject: "animal"`). `subject: "object"` needs no weights and returns silhouette `geometry` only.
- **`engine: "sam3d_body"` (CUDA, ~2 GiB VRAM, 4 GiB lease, SAM License):** select explicitly for human joints with camera depth order and `visibility` (`seen`/`covered`). Reuses figure masks from `layerset` or `elements` when given; has no dense face landmarks.
- **Outputs:** `keypoints.json` (canvas pixels, top-left origin, `l_`/`r_` are the subject's own sides; mirrored consistency lowers confidence and `side_agreement < 1` flags left/right doubt) and `preview.png`. Supply `mask` to exclude cast shadows from silhouette contact points, and `layerset` for `pivots`.

## Review

In preview.png the subject's left is red and its right is blue. Check that sides are right and that faint (unsure) lines are not used as joints.

Run `./art describe keypoints --full` for fields, defaults, outputs and requirements.

## Known issues

- Bench fails (84 of 94 cases): illustrated animals often have one or two misplaced points, crossed legs in three-quarter views can swap left/right below the hips, and hands against the body are rough.
- auto keeps dwpose; select sam3d_body explicitly when needed.
- Statues, mannequins and posters can be detected as people: inspect preview.png or restrict with box or mask.
- Confidence measures placement certainty, not visibility (far eyes in side views are still placed). Check sam3d_body joints marked guessed: true / visibility: covered against the image.
