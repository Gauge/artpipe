# maskparts

Track boxed parts with SAM 2.1 Hiera and optionally inpaint joint margins.

Bind a still or naturally ordered equal-size PNG directory. Give each lowercase part a first-frame box [left,top,right,bottom] in pixels.
For hidden pixels supply joint (same coordinates), margin radius in pixels and prompt together. The joint window follows the tracked bounds by translation.
Keep the joint box inside the figure. The margin grows to all sides of the part inside that box: with a box over the outer outline, 6 of 8 sleeves got a strip of backdrop colour. With the box moved inside, 3 of 4 came out clean and the fourth kept a small spot.
A box over two materials can track only one: with a rolled sleeve and a bare or gloved arm, SAM kept the hand and lost the sleeve (2 of 8). Box them as two parts, or add a correction.
engine=anime is for non-commercial, non-production use only and is not measured.
SAM runs on CPU with the files in sam.lock.json (default small) or tiny.lock.json (segmenter=tiny) under the shared models folder. Only fills require ComfyUI and the selected inpaint engine.
Read filled alpha and straight RGBA from masks/NAME-NNNN.png and layers/NAME-NNNN.png. Reference the first pose with @asset/layers/arm-0000.png.
Run eval/artpipe/puppet_inputs.py then ./art plan workflows/artpipe/maskparts.json --inputs '{"frames":"tmp/puppet/0/frames"}' --save parts17 and ./art run data/artpipe/jobs/parts17.json.
Pair corrections with correction_frames and, for multiple parts, correction_parts. White marks foreground, black background and gray fractional alpha. Leave unchanged pixels transparent.
Optical flow carries edits in both directions before joint fills. Inspect matte-preview/NAME-0000.png and motion-compensated alpha differences in matte.json. Add keys around occlusions.

## Example brief

```json
{"goal": "maskparts", "input": "$frames", "parts": {"arm": {"box": [128, 89, 207, 186], "joint": [116, 91, 153, 133], "margin": 12, "prompt": "continuous teal sleeve"}, "body": {"box": [56, 38, 151, 203]}}}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe maskparts --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `directory` or `image` | Required |  |
| `corrections` | list of `image` | Optional | Source-sized grayscale alpha or RGBA strokes, one per correction frame. |
| `parts` | `object` | Required | Nonempty map of lowercase part IDs to {box:[left,top,right,bottom], joint?, margin?, prompt?}. Supply joint, integer margin >= 1 and nonempty prompt together. |
| `engine` | `str` · `"sdxl"`, `"anime"` | `"sdxl"` |  |
| `steps` | `int` · at least 1 | `null` | Inpaint sampling steps. Supply inside a job step, since steps is reserved on briefs. |
| `denoise` | `num` · 0 to 1 | `null` |  |
| `grow` | `int` · at least 0 | `null` |  |
| `segmenter` | `str` · `"small"`, `"tiny"` | `"small"` | SAM 2.1 Hiera Small 184 MB or Tiny 156 MB, Apache-2.0. CPU, 0 VRAM for tracking. Tiny took 20–27 s per warm 6–8 frame clip. |
| `correction_frames` | `list` | `null` | One zero-based frame index per correction (unique per part). A single correction defaults to frame zero. |
| `correction_parts` | `list` | `null` | One known part name per correction, required for multiple parts. |
| `edge_radius` | `int` · at least 0 | `0` | Radius for local foreground and background color estimation in pixels (needs cv2 when nonzero). Zero keeps the initial edges. |
| `spill` | `str` | `null` | Known background #rrggbb to remove from fractional edges (needs cv2). |

## Outputs

Primary file `tracks.json` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `tracks.json` | `json` | Yes |
| `layers` | `directory` | Yes |
| `masks` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `torch`, `transformers`, `torchvision` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 11264 | 9216 | 8 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

Models sdxl, anime

## Review

Compare bounds, joint texture and lost parts across frames.

Use `./art describe maskparts --full` for integrity overrides.

## Results

- 4/6 showcase examples marked `works` and 2 marked `limitation` on 2026-12-16 (`output/showcase/maskparts/showcase.json`).

## Known issues

- “The masks omit the blue lenses and leave a few isolated pixels inside the rings.” (`output/showcase/maskparts/showcase.json`, `goggles`)
- “The supplied matte leaves a dark patch in the bowl and a faint halo at the side.” (`output/showcase/maskparts/showcase.json`, `ic-glasstrack`)
