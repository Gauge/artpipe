# layerfill

Complete the hidden parts of every layer, on the CPU or with a generative engine, keeping visible pixels exact.

See docs/artpipe/LAYERS.md for the staged workflow (openings via layerwork do=gaps come before layerfill). Every pixel any layer above covers is first filled on the CPU from the layer's own visible pixels. The shared fill engine (`auto` / `shared`, FLUX.2 Klein) then generates only the pixels hidden completely, so the recomposite stays exact. Completed pixels are marked per layer (masks/*.completed.png). fill.json records the engine, the pixels it generated per layer and its licence. Checks are advisory notes only (they never refuse a fill or fall back to grey CPU fill). Object layers are filled only near their visible edge (reach), where movement shows them. engine=source routes to the shared fill with the picture's own generation settings and emits a plain note. Treat every fill as a draft.

## Example brief

```json
{"goal": "layerfill", "layerset": "$layerset", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layerfill --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `layerset` | `layerset` | Required | layerset.json to complete. |
| `input` | `image` | Optional | The original picture (defaults to the layerset composite). |
| `settings` | `image` or `json` | Optional | File that carries the picture's generation settings when the picture lost them: the original download, or a JSON Civitai image record. |
| `proposals` | `json` | Optional | Earlier layerfill fill.json holding saved choice-sheet candidates to apply with choose without re-running the model. |
| `pixel_art` | `bool` | `null` | Leave out: the picture itself says whether it is pixel art and how large a cell is. true or false wins over that. In pixel art every cell of a layer is one colour, and is there or is not. |
| `layer` | `str` | `null` | Foreground layer name to remove and paint behind (default: primary covering layer). |
| `layers` | `list` | `null` | Multiple foreground layer names to peel front to back via layer_fill_shared.fill_sequence. |
| `choose` | `str` | `null` | Candidate ID (e.g. whole_1) picked from choice_sheet.png for `layer`; call again with another ID to repaint that place. |
| `choices` | `object` | `null` | Map {layer_name: candidate_id} picked from choice_sheet.png for multiple places. |
| `edit_model` | `str` | `null` | Model of the drafts that take something away: klein-4b (default), klein-base-4b, klein-9b, flux3-klein (FLUX.3 under the conditional FLUX Kommunity License), qwenedit. Only the model you name is used; flux3-klein wants your own long `prompt`. |
| `prompt` | `str` | `null` | Your whole sentence for the draft, sent as it is instead of the built "Remove ...". Drawn on the whole unmarked picture with two seeds. |
| `drafts` | `list` | `null` | Several asks in one call, all on one sheet: [{"edit_model"?, "prompt"?, "for"?}]. Without `prompt` the built sentence is used. `for` names the layer it is about where `layers` has several. |
| `redraw` | `str` | `null` | With `proposals` and without `choose`: "failed" draws again only the asks whose model failed in that report, with their own model, sentence and seed, and adds them to the sheet to choose from. |
| `unattended` | `bool` | `false` | When true and choose is omitted, let fill_behind pick by itself (marked not looked at): drafts whose notes say the thing still stands come last, then fitted whole cuts lead. |
| `method` | `str` · `"auto"`, `"nearest"`, `"pushpull"`, `"smooth"`, `"telea"`, `"ns"` | `"auto"` | CPU colour method for the first fill (auto: nearest for flat art, else smooth). |
| `extent` | `str` · `"given"`, `"hull"`, `"background"` | `"hull"` | Hidden shape: given keeps each layer's alpha, hull adds its covered convex hull. |
| `engine` | `str` | `"auto"` | Hidden fill engine: auto (default: shared fill with FLUX.2 Klein removes the subject from the whole picture; where it is not installed, the run stops and names these other ways), shared (same as auto), source (routes to the shared fill with the picture's own checkpoint, LoRAs and sampler from PNG/EXIF metadata or the `settings` file), cpu (no model, plain flat backgrounds), or an engine another module registers (see ./art describe layerfill --full). The CPU fill runs first; an engine that crashes stops the step. The report's `settings` names what was used and missing. |
| `recipe` | `object` | `null` | Condition a model fill (`shared` / `source`, or another registered model engine; `cpu` is refused) on a generation recipe: engine, model, prompt, negative, loras ([{file, weight}], applied in order), seed, cfg, steps, sampler, scheduler, image_engine (sdxl, klein, zimage or anime: what generated the picture) and size ([w, h], the generation size). With `engine=source`, pass the picture or metadata file in `settings` instead of a hand-written recipe. |
| `reach` | `int` · 0 to 8192 | `null` | How far, in pixels, the guessed hidden shape of an object layer reaches from its visible part. Unset: 1/30 of the longer side (40 at 1216); 0: no limit. Backgrounds and extent given are never cut. |
| `check` | `str` · `"pixels"`, `"look"`, `"off"` | `"look"` | Advisory fill checks recorded as notes (never refuses a fill or falls back to CPU): pixels (colour, detail and edge comparison), look (also SAM 3 for heads, faces, people and scene objects; one extra model load), or off (skip checks). |
| `retry` | `list` | `null` | Kept for saved job compatibility. layer_fill_check is notes-only on the layer line and does not refuse fills or fall back to CPU fill. |
| `leftovers` | `bool` | `true` | Before the fill, move the subject's glow, loose strands and contact shadow from the scene layers behind it to the subject, as thin opacity; the picture stays the same. false: leave them in the scene. |

## Outputs

Primary file `layerset.json` via `python+comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `layerset.json` | `layerset` | Yes |
| `layers` | `directory` | Yes |
| `masks` | `directory` | Yes |
| `composite.png` | `image` | Yes |
| `fill.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | 8192 | 64 | 240 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

A layer step counts as good only when each layer was looked at alone on a colour that is not in the picture and once moved. "Rest 0 of 255" says nothing about that. Move each occluding layer aside and look at what it uncovers: continuous lines, no smears, no seams, and no outlines or foreign paint left in the layers beneath.

Use `./art describe layerfill --full` for integrity overrides.
