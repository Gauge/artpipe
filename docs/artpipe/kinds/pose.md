---
audience: caller
covers: [tools/artpipe/pose_lib.py, tools/artpipe/pose_edits.py, tools/artpipe/pose_check.py, tools/artpipe/visual.py]
verified: 4f35f1ff4
---
# pose: a figure in a given pose
Read when: generating a figure from a named pose, keypoints or a control map

Inspect hands, figure shape and any held object even if the measured joints pass.

Fields and defaults: `./art describe pose`. `./art route pose` lists the named poses.

`pose` generates with SDXL or a model of its family from a named rig, a COCO-18 `keypoints` list or a prepared `control` image. An IP-Adapter `reference` is optional.

The figure is checked: its joints are found in the picture and compared with the skeleton. When a limb is too far off,
the step generates again with the next seed, up to four pictures, and keeps the closest as `pass-01.png`. `pose.json` lists
every try, and a figure that never takes the pose is named in `warnings`. This needs the `dwpose` component
(`./art install --component dwpose`); without it plan, doctor and `./art install --dry-run` warn before the run, and `pose.json` says the pose was not checked. A prepared `control` image and
`batch_size` above 1 are not checked.

The measured joints alone decide. Another seed is another picture and may lose the style or a held thing or gain an arm. So `warnings`
name a try that was not the first: compare it with the other tries in `pose.json`. If you have named a model for the role `gate`, it is
asked once about the kept figure and its remark stands there as an [unproven hint](../workflows/picture-review.md).

Small pictures are generated at SDXL's own area and shrunk. A named pose is also put in words in front of the prompt, unless
`"added_words":false` is set; the plan shows the words. `sit` and `crouch` are three-quarter views, because from the front bent legs read as standing;
`yaw` turns them.

## Control maps and references

- The default `pose` control is [Xinsir Union SDXL 1.0](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) (Apache-2.0 with SDXL base terms). Use `"controlnet":"openposexl2"` only for non-commercial research. 
  Use `"control_type":"pose"` (default) for rigs or prepared OpenPose maps. Union also accepts `"control_type":"depth","control":"@distance"` from a depth step or `"control_type":"canny","control":"input/edges.png"` for prepared edges.
  Set `strength` for geometry (default 1) and `weight` for the reference (0.55). CLIP center-crops by default. Use `"reference_fit":"pad"` to retain the whole figure.
  With a `reference`, `role` defaults to `subject` (standard IP-Adapter). Set `"role":"appearance"` to transfer style across the image. This can reduce copying of objects from the reference. Check clothing and accessories for carryover. Each masked reference keeps its own role.
  The default `reference_stage` is `refine` (second pass with `denoise` 0.36). Use `initial` for one reference-guided pass or `both` to guide layout and refinement together.

## The same person in another pose

Supply an optional `pose` name from `./art route edit` or 18 normalized COCO-18
`keypoints` triples `[x,y,confidence]`. Artpipe appends the skeleton after the
input and any explicit references. Inspect `control.png` and adjust `figure_scale`
to resize the skeleton around the canvas center. For a prepared pose image,
include it directly in `references` and omit the skeleton fields.

```sh
./art make edit '{"input":"input/character.png","pose":"wave","seed":17,"prompt":"Keep the person, clothes and style from image 1. Use image 2 only for the pose. Show the full figure waving with one open hand."}'
```

Describe the gesture explicitly. Klein interprets the reference freely.
Check fingers, left and right, and contact with the ground before using a frame.

## Regions

Masks and boxes per region: [regional guidance](edit.md#regional-guidance).
