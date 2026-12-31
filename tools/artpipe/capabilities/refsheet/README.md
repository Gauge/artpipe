# refsheet

Generate eight registered views of a clothed adult with transparent cut-outs, camera and review measurements.

Check identity, pose and accessories in every view before you use it.

Use character.json with words, style, age (18 or older), height in metres and seed. Put a finished front.png or reference images in given. The front determines the outfit. Each new angle runs as its own Klein job and is cut out by the cutout step. Keep work under output/ to resume. A local vision profile adds clothing observations. It also names the small things of the front with place, colour and stratum (front, back or none) for every other view, says in a further try what was missing or misplaced, and adds a single missing thing by a masked edit. Hard light on the face of the front is named before the second view. A front that Artpipe made (none given, or front_by set to artpipe in character.json) is then generated once more in even light and front_first.png keeps the first one. A front given by the user stays, or only its light is evened, and front_proposal.png offers the drawing. Missing observations remain open. See step.json for measurements and every seed.

## Example brief

```json
{"goal": "refsheet", "character": "$character", "work": "output/six/example/_sheet"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe refsheet --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `character` | `json` | Required | An adult character description in JSON. |
| `given` | `directory` | Optional | A finished front.png or pictures of the same person. |
| `work` | `str` | Required | Private working folder under output/ for resumable drawing jobs. |
| `tries` | `int` · 1 to 4 | `4` | Maximum drawings per view. |
| `edit_engine` | `str` · `"klein"`, `"qwenedit"` | `"klein"` | Edit model for turnaround and repair drawings (default klein). |
| `cutout_engine` | `str` | `"feynobg"` | Cutout engine for view segmentation (default feynobg). |
| `shading_mode` | `str` · `"realistic"`, `"stylized"` | `"realistic"` | Lighting strictness for front light checks: realistic checks all shadows, stylized only eyes in shadow. |
| `steps` | `int` · 1 to 200 | `null` | Sampling steps override for generated views. |
| `sampler` | `str` | `null` | ComfyUI sampler override for generated views. |
| `scheduler` | `str` | `null` | ComfyUI scheduler override for generated views. |
| `cfg` | `num` · 0.1 to 30 | `null` | CFG override for generated views. |

## Outputs

Primary file `sheet.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `sheet.png` | `image` | Yes |
| `sheet` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4000 | 600 | 3600 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check the turn, arm and foot position, visibility of each garment and one-sided details against the front. Inspect the cut-outs enlarged at the crown, along sleeves and back and at the soles.

Use `./art describe refsheet --full` for integrity overrides.
