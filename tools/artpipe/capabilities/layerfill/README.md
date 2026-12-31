# layerfill

Complete the hidden parts of every layer, on the CPU or with a generative engine, keeping visible pixels exact.

Read when: filling hidden pixels covered by front layers in a layer set while keeping visible pixels exact. Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) for the full workflow, and open gaps with [layerwork](../layerwork/README.md) (`do: "gaps"`) before running `layerfill`.

## Fill hidden areas

Pass `layerset` (and optional original `input`, which defaults to the layer set's composite). A processor fill runs first from each layer's visible pixels; then the default shared engine (`auto` / `shared`, FLUX.2 Klein) generates only completely hidden pixels so the resting composite stays exact. Completed pixels are recorded in `masks/*.completed.png`, and `fill.json` logs the engine, generated pixel counts and licence.

```sh
./art plan '{"steps":[{"id":"fill","kind":"layerfill","layerset":"@RUN:order/layerset.json","input":"input/still.png","seed":17}]}' --save fill-layers
```

- **Engines:** `auto` / `shared` uses FLUX.2 Klein (stops if uninstalled and lists alternatives); `source` routes to the shared fill using metadata from the picture or `settings`; `cpu` runs without a model for flat backgrounds (`method`: `auto`, `nearest`, `pushpull`, `smooth`, `telea`, `ns`). Object layers fill only near their visible edge (`reach`, default 1/30 of the longer side; `0` removes the limit; backgrounds and `extent: "given"` are never clipped).
- **Selecting drafts and retries:** Pass `layer` or front-to-back `layers` to generate candidates on `choice_sheet.png`. Apply a chosen candidate without regenerating by passing the prior `fill.json` in `proposals` with `choose` (single layer) or `choices` (`{layer: id}`). Set `unattended: true` to auto-pick (marked `not looked at`). Use `edit_model`, `prompt`, `drafts`, and `redraw: "failed"` (with `proposals` and without `choose`) as in [removal drafts](../../../../docs/artpipe/REMOVALS.md).
- **Advisory checks:** `check` (`look`, `pixels`, or `off`) writes advisory notes only and never refuses a fill or falls back to processor fill. Treat every fill as a draft and inspect every layer alone and moved.

## Review

A layer step counts as good only when each layer was looked at alone on a colour that is not in the picture and once moved. "Rest 0 of 255" says nothing about that. Move each occluding layer aside and look at what it uncovers: continuous lines, no smears, no seams, and no outlines or foreign paint left in the layers beneath.

Run `./art describe layerfill --full` for fields, defaults, outputs and requirements.
