# region_variant

Generate one region anew of a picture or layer from a text, N times, as registered swap parts with everything outside unchanged.

Crops around the region, generates it, moves an instruction edit back onto the original by the pixels around the region, and pastes it so that no pixel outside the region changes. Each variant is a full-canvas transparent NN.part.png and a NN.composite.png. variants.json (artpipe.regionvariants/1) lists per variant the files, box, pivot, blend, seed and measured checks: outside_changed, recomposite_max, changed_share, seam_band, registration (shift found and left, in pixels) and boundary. boundary.touch is the share of the region's edge the new content reaches; boundary.spill is the share where the raw drawing also goes on outside, so it was cut off. Nothing here judges whether the picture shows what was asked.

## Example brief

```json
{"goal": "region_variant", "input": "$picture", "mask": "$door", "prompt": "Open the door", "count": 2}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe region_variant --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | The picture, or one RGBA layer on its canvas. |
| `mask` | `image` | Optional | Source-sized region, white marks what may change. |
| `protect` | `image` | Optional | Source-sized mask of pixels to keep, taken out of the region. |
| `plate` | `image` | Optional | What lies behind the region with the old thing removed. Lets a transparent layer change shape, and cleans the edge colours of cut=object. |
| `references` | list of `image` | Optional | Reference pictures for engines that take them. |
| `prompt` | `str` | Required | What the region should show: an instruction for klein and qwenedit ("Open the door"), a description for the others ("an open door"). |
| `box` | `list` | `null` | Region as [x0, y0, x1, y1] pixels, instead of a mask. |
| `part` | `str` | `null` | Region by name, found with SAM 3, instead of a mask. |
| `grow` | `int` · 0 to 2048 | `null` | Widen the region by this many pixels first, for a new thing larger than the old one. A part found by name is widened by 0.66 % of the picture's longer side (8 px of 1216) unless you say otherwise, so that the old thing's outline goes too; mask and box stay as given. |
| `count` | `int` · 1 to 16 | `1` | Number of variants. Variant k uses seed + k - 1. |
| `engine` | `str` · `"klein"`, `"klein_inpaint"`, `"qwenedit"`, `"sdxl"`, `"anime"`, `"zimage"` | `"klein"` | Engine that generates the region. |
| `keep_words` | `bool` | `true` | For klein and qwenedit: add "Keep everything else exactly the same." after the prompt. false sends your words alone. The plan shows it under prompt_additions. |
| `recipe` | `object` | `null` | The picture's own generation recipe: engine, model, prompt, negative, loras, seed, cfg, steps, sampler, scheduler. Settings apply when its engine is the one used; variants.json lists the keys used and ignored. |
| `negative` | `str` | `null` | What to avoid, for engines that take it. |
| `cut` | `str` · `"region"`, `"object"` | `"region"` | region: the part is the whole region and gives the composite over the original. object: the part is the new thing's own outline, for use over a clean plate. |
| `object` | `str` | `null` | Name of the new thing to cut out with cut=object (default: part). |
| `pivot` | `list` | `null` | [x, y] recorded for every variant (default: centre of the region before growing). |
| `context` | `num` · 0 to 4 | `null` | Surroundings generated with the region, as a share of its larger side. |
| `feather` | `int` · 0 to 256 | `null` | Inward blend at the region's edge in pixels (default 6). |
| `strength` | `num` · 0 to 1 | `null` | Redraw strength for sdxl, anime and zimage. |
| `work_pixels` | `int` · 0 to 4194304 | `null` | Area the crop is generated at. |

## Outputs

Primary file `variants.json` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `variants.json` | `json` | Yes |
| `region.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `outside_unchanged` | Structural |
| `part_recomposes` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |
| Nodes | `LoadImage`, `SaveImage`, `VAEDecode` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 11922 | 8192 | 32 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Compare each NN.composite.png with the picture at full size: the region shows what was asked, the style matches and the edge does not show. With klein or qwenedit, boundary.spill above about 0.1 usually means the new thing was cut off: rerun with a larger grow. A light that shines past the region also raises it, and there a larger grow only makes a larger visible patch. A cut=object part has a hard edge: soften or matte it where that shows. A changed_share near 0 means the request was ignored. No check tells whether the picture shows what was asked.

Use `./art describe region_variant --full` for integrity overrides.

## Known issues

- Its bench covers registration, pasting and cutting only, with a stand-in renderer. Judged by eye, klein showed what was asked in 14 of 16 tries, klein_inpaint in 9 and sdxl in 8; qwenedit, anime and zimage are untested.
- A cut=object part has a hard edge.
- plate and recipe have only been tested with the stand-in renderer.
