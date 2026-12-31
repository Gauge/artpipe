# segment

Find named parts or geometrically prompted regions and return one soft or hard mask per part with layer order and confidence.

Run `./art doctor --job JOB` before starting. If the text engine has no installable weights, supply a source-sized mask to the next step, or use `engine: sam2`, `sam2_variant: small` with boxes or points. Install the geometric model with `./art install --component sam2.1-hiera-small`.

Segment named parts, caller vocabularies or geometrically prompted regions into per-part masks (`masks/<name>.png`), a coloured `preview.png` for inspection, a raw back-to-front numeric `labels.png`, `parts.json` and `inputs.json`.

Supply `parts` (a map of caller part IDs to `prompt`/`phrases`, `box` `[x0,y0,x1,y1]`, `points` `[[x,y],...]`, `negative_points`, or `layer`), a caller `vocabulary` list to sweep, or both. No fixed subject or character vocabulary is built in.

All weight loading runs inside isolated `python -I` workers using verified `.safetensors` files only and shares the GPU broker queue at priority 1. Unsupported engine/input combinations (such as text-only prompts on `engine='sam2'` or point prompts on `engine='florence2'`) fail at plan time with capability facts and supported engine alternatives.

## Example brief

```json
{"goal": "segment", "input": "$image", "parts": {"shade": {"prompt": "lampshade"}, "base": {"prompt": "lamp base"}}}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe segment --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` or `directory` | Required | Source image, or a directory of equal-size PNG frames when track=true. |
| `depth` | `image` | Optional | Optional source-sized grayscale depth image for over_under on a still. Use the depth step's depth.png. |
| `parts` | `object` | `null` | Mapping of part IDs to {prompt?, phrases?, box?, within?, negative_boxes?, points?, negative_points?, layer?, side?, stratum?, part?, parent?, singular?}. Several phrases are other words for one thing. When a part is made of several things, name each in `things`, and what must stay out in `without`: {"subject": {"things": ["seated man", "laptop"], "without": ["cardboard box"]}}. An entry is words or an object with its own box or points. Each thing is looked up alone and has its own finding under `things` in parts.json. A missing one stops the step and is named. `within`: [x0,y0,x1,y1] keeps to one part of the picture, for one thing or for all `things`. Use stratum front, back or none, and part and parent where you know them. Supply parts, vocabulary or both. |
| `vocabulary` | `list` | `null` | Caller-supplied part vocabulary (strings or part objects) swept and deduplicated on the image. Supply parts, vocabulary or both. |
| `engine` | `str` · `"sam3"`, `"grounded_sam2"`, `"florence2_sam2"`, `"florence2"`, `"vlmsam"`, `"clipseg"`, `"sam2"` | `"sam3"` | Segmentation engine. Unsupported prompt/engine combinations fail at plan time with facts and alternatives. |
| `sam2_variant` | `str` · `"large"`, `"small"`, `"tiny"` | `"large"` | SAM 2.1 Hiera backbone size used by sam2, grounded_sam2, florence2_sam2, vlmsam and tracking. |
| `dino_variant` | `str` · `"mm_large"`, `"base"` | `"mm_large"` | GroundingDINO detector variant for grounded_sam2 (mm_large or base, both Apache-2.0). |
| `mask_mode` | `str` · `"hard"`, `"soft"` | `"hard"` | Output binary 0/255 masks (hard) or continuous 0..255 probability masks (soft). |
| `overlap` | `str` · `"over_under"`, `"disjoint"`, `"allow"` | `"over_under"` | Overlap rule: over_under separates parts marked stratum front and back and measures the outline, plus depth if supplied, where order is unclear. It keeps both masks and asks where it cannot tell. disjoint carves by layer order. allow keeps raw masks. |
| `clip_foreground` | `str` · `"auto"`, `"alpha"`, `"flat"`, `"none"` | `"auto"` | Foreground clipping rule: auto clips alpha or 4-edge studio backdrops while leaving full-frame scenes unclipped. |
| `threshold` | `num` · 0.01 to 1.0 | `0.45` | Primary grounding confidence threshold in [0.01, 1.0]. |
| `min_threshold` | `num` · 0.0 to 1.0 | `0.15` | Fallback confidence floor when no phrase reaches threshold (must not exceed threshold). |
| `mask_threshold` | `num` · 0.01 to 0.99 | `0.5` | Pixel probability threshold for hard mask binarisation. |
| `feather` | `int` · 0 to 64 | `0` | Optional inward smoothstep feather radius in pixels when mask_mode='soft'. |
| `unnamed` | `bool` | `false` | Report connected foreground regions left uncovered by all detected part masks. |
| `instances` | `bool` | `false` | Also write each separate instance of a part to instances/<part>_iNN.png and list them in parts.json, even when they touch. Not used with track. |
| `min_unnamed_share` | `num` · 0.0005 to 0.5 | `0.01` | Minimum foreground area share for an uncovered region to be reported when unnamed=true. |
| `yaw` | `num` · -360 to 360 | `0` | Optional subject view yaw in degrees for left/right paired part selection. |
| `track` | `bool` | `false` | Propagate first-frame part boxes across an ordered PNG directory with SAM 2.1 video memory (also writes tracks.json; enabled automatically when input is a directory). |
| `device` | `str` · `"auto"`, `"cuda"`, `"cpu"` | `"auto"` | Execution device inside the isolated python -I model worker. |
| `min_parts_found` | `int` · at least 1 | `null` | Optional integrity floor on the number of requested parts found. |

## Outputs

Primary file `parts.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `parts.json` | `json` | Yes |
| `inputs.json` | `metadata` | Yes |
| `labels.png` | `image` | Yes |
| `preview.png` | `image` | Yes |
| `masks` | `directory` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `has_parts` | Structural |
| `parts_found` | >= `min_parts_found` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `torch` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 6000 | 8192 | 8 | 3 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Inspect `preview.png` and per-part mask boundaries, occlusion layer order, small/thin part coverage and missing or merged parts at full resolution.

Use `./art describe segment --full` for integrity overrides.
