---
audience: caller
covers: [tools/artpipe/pose_lib.py, tools/artpipe/pose_edits.py, tools/artpipe/pose_check.py, tools/artpipe/visual.py]
verified: 7752c897f
---
# pose: a figure in a given pose
Read when: generating a figure from a named pose, keypoints or a control map

Inspect hands, figure shape and any held object even when measured joints pass. Fields and defaults: `./art describe pose`; named poses: `./art route pose`.

`pose` generates with Stable Diffusion XL (`sdxl`) or a model of its family from a named rig, 18-point COCO skeleton `keypoints` or a prepared `control` image, plus an optional Image Prompt (IP)-Adapter `reference`.

## Automatic pose check

Generated figures are checked against the skeleton using DWPose (`./art install --component dwpose`). If limbs are too far off, the step generates up to four takes total (initial plus up to three retries) with incremented seeds and keeps the closest in `pass-01.png`, listing every try and any unreached pose in `pose.json`. Without `dwpose`, plan, doctor and `./art install --dry-run` warn and `pose.json` marks the pose unchecked. Prepared `control` images and `batch_size > 1` are not checked.

Only measured joints decide retries, so a later seed can alter style, props or limbs; `warnings` flag any kept try after the first so you can compare all tries in `pose.json`. If a model is configured for role `gate`, its remark appears as an [unproven hint](../workflows/picture-review.md).

Small sizes generate at Stable Diffusion XL's native area and shrink. Named poses prepend pose words unless `"added_words":false` or a `yaw` is set (shown in the plan). `sit` and `crouch` default to three-quarter views; `yaw` rotates them.

## Control maps, references and reposing

- Default ControlNet: [Xinsir Union SDXL 1.0](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) (Apache-2.0 with Stable Diffusion XL base terms); accepts `control_type` `pose` (default), `depth` (`control: "@distance"`) or `canny` (`control: "input/edges.png"`). Use `"controlnet":"openposexl2"` only for non-commercial research.
- Geometry `strength` defaults to 1.0; `reference` `weight` defaults to 0.55. Set `"reference_fit":"pad"` to keep the whole figure instead of centre-cropping. `role` defaults to `subject` (set `appearance` to transfer style and check for carried-over items; each masked reference keeps its own role). `reference_stage` defaults to `refine` (`denoise` 0.36); `initial` or `both` guide layout too.
- **Same person in another pose:** pass `pose` (`./art route edit`) or 18 normalized `[x, y, confidence]` `keypoints` to `edit`. Artpipe appends `control.png` after `input` and explicit `references`; adjust `figure_scale` if needed, or include a prepared pose image directly in `references`. Describe the gesture explicitly and check fingers, left/right handedness and ground contact.

```sh
./art make edit '{"input":"input/character.png","pose":"wave","seed":17,"prompt":"Keep the person, clothes and style from image 1. Use image 2 only for the pose. Show the full figure waving with one open hand."}'
```

For per-region masks and boxes, see [regional guidance](edit.md#regional-guidance).
