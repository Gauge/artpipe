# refset

Reference images for 3D character modelling and rigging from any character reference, generated in a chosen target style.

Turning a character across views is still unreliable; inspect every view before accepting.
Generates the images listed in a refset spec (default workflows/artpipe/refset/modelsheet.json) for one character, in the style named by style or style_file.
Each image is an edit of the canonical front (body_front, made first from input) with the spec's camera, pose, expression, outfit, flat delit lighting and plain background, plus a whole-body pose skeleton from refrig (body, feet and both hands).
Body, base, layer and ROM views share one canvas, ground line and centre axis; standing views share the figure height and ROM poses keep the front's scale.
Head views and expressions derive from head_front. Without description the configured describe role reads one sentence about the character from input. Plan shows it under prompt_additions if the endpoint is recorded as free (metered=false). For any other endpoint plan names it, and only the run sends the picture. refset.json keeps it as description with description_from, and your own description replaces it. Without that role plan warns, because the edit model can then change skin colour, age or the kind of being.
The result warns when a face came back much lighter or darker than in input. It cannot judge faces that the pose finder does not see, such as a robot's, or a wrong age.
Pass images to pick a subset by name, group:NAME or tag:NAME; dependencies are added.
refset.json lists every image with its camera, requested keypoints in output pixels, prompt, seed, references and placement, for checks and later 3D steps.
Base views use a plain form-fitting full bodysuit, a neutral body that garments layer over.
Measure a finished set with eval/artpipe/refset/measure.py.
For gated builds pass candidates=N and feed the gate's accepted body_front and head_front back as canon_body and canon_head (eval/artpipe/refset/build.py does this).

## Example brief

```json
{"goal": "refset", "input": "$character", "style": "anime_realistic", "images": ["group:body", "head_front", "expr_happy"], "description": "short silver hair, red scarf on the left shoulder"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe refset --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Character reference in any style, ideally a full-body front view. |
| `input_three_quarter` | `image` | Optional | Optional reference of the same character at yaw 45 (turned to face image-left). |
| `input_side` | `image` | Optional | Optional reference at yaw 90 (the character's left side, facing image-left). |
| `input_back` | `image` | Optional | Optional reference from the back. |
| `spec` | `json` | Optional | Another artpipe.refset.v1 spec. Default: workflows/artpipe/refset/modelsheet.json. |
| `style_file` | `json` | Optional | An artpipe.refstyle.v1 style definition; overrides style. |
| `canon_body` | `image` | Optional | An accepted body_front from an earlier set: used instead of generating it. |
| `canon_head` | `image` | Optional | An accepted head_front from an earlier set: used instead of generating it. |
| `canon_side` | `image` | Optional | An accepted body_side. With turn_method direct_edit, the back-facing turns (135, 180 and 225 degrees) become Klein edits of the front with this side view as a second image, so hanging hair keeps its length. |
| `brief` | `json` | Optional | A character brief (artpipe.character_brief/1, ./art brief). With front_method generate, body_front is made from it: input (the pose and outfit source) and the brief's other source images, each told which roles it gives, plus the brief's items, palette, proportions and style, render, lighting and expression text in the prompt. Without style or style_file the front uses engine (default klein). |
| `style` | `str` | `null` | Name of a style file in workflows/artpipe/refset/styles. |
| `engine` | `str` · `"klein"`, `"qwenedit"` | `null` | Edit engine for generated images; overrides the style's. |
| `cutout_engine` | `str` | `"birefnet"` | Cutout engine for background removal in refset views (default birefnet). |
| `steps` | `int` · 1 to 200 | `null` | Sampling steps override for generated refset views. |
| `sampler` | `str` | `null` | ComfyUI sampler override for generated refset views. |
| `scheduler` | `str` | `null` | ComfyUI scheduler override for generated refset views. |
| `cfg` | `num` · 0.1 to 30 | `null` | CFG override for generated refset views. |
| `images` | `list` | `null` | Image names, group:NAME or tag:NAME. Default: every core image. |
| `description` | `str` | `null` | Plain facts about the character that the images must keep: age, skin or surface colour, hair, kind of being. Without it and without a brief, the describe role reads one sentence from input; plan shows it or names the endpoint, and your own words replace it. |
| `items` | `list` | `null` | Accessories and props to isolate (item_* images). |
| `layers` | `list` | `null` | Clothing layers from innermost to outermost (layer_* images). |
| `materials` | `list` | `null` | Materials for swatch_* images. |
| `proportions` | `object` | `null` | Skeleton proportions (heads, shoulder_width, hip_width, upper_arm, forearm, hand, foot); overrides the style's. |
| `view_lora` | `bool` | `false` | Use the style's view LoRA and its trigger words for turned views. |
| `front_method` | `str` · `"generate"`, `"arms_edit"`, `"keep"` | `"generate"` | How body_front is made. generate: edit the input into the posed view. arms_edit: re-pose only the arms of an input that is already the approved front (masked Klein edit), keeping every other pixel; the pose check then takes head, hips, legs and feet from the input. keep: the input is the front as it is (its detected joints are the requested pose; hands it hides are not required). |
| `standing_pose` | `str` | `"apose"` | Rig pose of the standing body views (a refrig pose name). Use relaxed with front_method keep for an arms-down front, so the pose checks expect the arms it keeps. |
| `hand_pass` | `bool` | `true` | With front_method arms_edit: generate each hand anew in a 1024 px close-up masked Klein edit and paste it back, because the full-figure edit gives fists or stumps. |
| `hand_engine` | `str` · `"qwenedit"`, `"klein"` | `"klein"` | Edit engine of the hand close-ups. Klein gives open hands with separate fingers more reliably than Qwen-Image-Edit, though digit counts still need visual review. |
| `turn_method` | `str` · `"generate"`, `"direct_edit"` | `"generate"` | How the turned standing body views are made. generate: the plugin's posed-view job (references, skeleton). direct_edit: one edit of the accepted front per view, Klein for 45/90/135/225/270/315 degrees and Qwen-Image-Edit for 180; with canon_side the back-facing turns are Klein edits that also take the side view. |
| `matte` | `bool` | `true` | Cut each generated figure out with the cutout model, set it on the spec's flat background_rgb and save its mask under masks/. |
| `control` | `bool` | `true` | Give the edit model the posed skeleton image. |
| `input_views` | `bool` | `true` | Pass supplied input views as extra references for matching yaws. |
| `sheet` | `bool` | `true` | Write sheet.png with guide lines and palette.png. |
| `candidates` | `int` · 1 to 8 | `1` | Candidates per image with pinned seeds (seed+k), kept under candidates/NAME/ for the acceptance gate. NAME.png is candidate 0. |
| `seed_offset` | `int` · 0 to 100000 | `0` | Shift every image's pinned seeds, for regenerating gate failures. |
| `canon_scale` | `num` · 0.01 to 100 | `null` | Raw-to-canvas scale of the accepted body_front (its placement.scale), so ROM poses keep the front's scale. |
| `proportions_from` | `str` · `"input"`, `"style"` | `"input"` | Fit the skeleton to the character (DWPose on the input, then on the canonical front) or use the style's proportions. |
| `turnaround_sheet` | `bool` | `false` | Make body_side, body_side_right and body_back candidates from one turnaround-sheet edit per candidate (the style's sheet_lora), split into figures and assigned by measured facing. Views the sheet does not supply fall back to single-view edits. |
| `brief_images` | `bool` | `true` | With brief: pass the reference images. false makes body_front from the prompt and targets alone (no images, no skeleton). |
| `brief_crops` | `list` | `null` | With brief: close-up crops added as images after the sources, by key: face, expression, style:hair, style:cloth, style:hand. |
| `brief_hands` | `bool` | `false` | With brief and front_method arms_edit: pass each hand's crop from the brief's pose source as image 2. Reduces dark gloved hands, but close-up hand colour still drifts against flat design sheets. |
| `front_settings` | `object` | `null` | With brief and front_method generate: sampler settings put on the front's image edit, e.g. {"variant":"qwenedit-lightning8","steps":8} or {"distill":false} (qwenedit without its speed LoRA: 40 steps, cfg 4). Keys: variant, distill, steps, cfg. |
| `brief_hex` | `bool` | `true` | With brief: write palette hex codes after the colour names in the prompt. |

## Outputs

Primary file `refset.json` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `refset.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |
| Nodes | `UNETLoader`, `CLIPLoader`, `VAELoader`, `LoraLoaderModelOnly`, `ModelSamplingAuraFlow`, `CFGNorm`, `FluxKontextImageScale`, `TextEncodeQwenImageEditPlus`, `FluxKontextMultiReferenceLatentMethod`, `EmptySD3LatentImage`, `KSampler`, `VAEDecode`, `SaveImage`, `LoadImage` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | Unknown | Unknown | Unknown |

Models qwenedit, cutout, klein

## Review

Open sheet.png at full size: every body view must stand on the ground line with the guide lines crossing the same body parts. Check each image against its purpose in refset.json, one-sided items, hands and the target style.

Use `./art describe refset --full` for integrity overrides.
