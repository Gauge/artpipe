---
audience: caller
covers: [tools/artpipe/steer.py, tools/artpipe/choice.py, tools/artpipe/model_profiles.py, tools/artpipe/drawing_defaults.py]
verified: 4f35f1ff4
---
# Plan a picture
Read when: generating a still from words

The first result is a draft: [how a picture is made](../workflows/how-a-picture-is-made.md) says how to think from there on.

`./art route image` lists the models with their ranges, `hard_construction` numbers, licences and costs, and gives a brief.
`./art describe image` gives fields and the same `hard_construction` table (measured models, scope limits, licences and `not_measured_yet` models with memory needs).
Use `goal`, `prompt`, a pinned `seed`, a model and its settings. `size` is the size the model works at
(multiples of 16, minimum 64) and `deliverable_size` the finished one.

There is no default model, no single best-to-worst order for everything, and no default settings: weigh what the wish needs.
The `hard_construction` numbers come from eight hard-to-build wishes (one or two pictures per wish and model) and say nothing about beauty, faces, figures, community model styles or LoRAs; See [what the evidence covers](../PICTURE-EVIDENCE.md).
Every way in the answer has a `set`, the field that names the model, and `liked`: the ranges that liked public pictures of this model use and how many
pictures stand behind them. Pick a value from each range for `steps`, `cfg`, `sampler`, `scheduler` and
`size`; the answer leaves out what a model does not take. `tested` holds the settings of our own results.
A brief without a model gets the same list from `./art plan` instead of a job. A brief that names the model
only gets its ranges and the open fields. A value outside a range runs, and the plan says so in one line.

Read `licence` and `commercial` beside each model before commercial or production work. Give the exact words for lettering and
check the rendered text, or add the lettering separately. Request a plain backdrop for sprites. Vary the
wording if a picture fails; for hard constructions, change the model or repair one wrong part by masked edit. Inspect the result at actual size.

`variants` asks for separate seeded takes. Check [clean-up and size](../workflows/images.md#clean-up-and-size) before requesting these options.

Goal `pixel` draws a picture of the asked `size`, usually 1024 px, in pixel style. For a real grid of 32 or 64 cells take the next step yourself: [cutout](cutout.md), then [pixelize](pixelize.md).

## Following a line drawing

- **Whole picture:** pass the line drawing as `input` to `kind: edit` and ask it to paint the drawing. Compare the result with the drawing for moved or missing outlines.
- **`regions` with `control` on `klein`:** set `strength` to about 3. At the default of 1 the guided thing can fade or vanish.
- **`regions` with `control` on `sdxl`:** name the subject in the global prompt too, or it can be dropped.

## Matching a style or character

- **`references` (`engine: klein`):** Reference images can influence both subject and style. Say which traits to match and inspect the result for details carried over from the reference subject.
- **`loras`:** Applies a trained style or character LoRA to its matching model family (`./art route loratrain` to train one on your own set).
- **`look` (`looklock.json`):** Reuses an approved model, LoRAs, seeds and references to guide later shots (`./art route looklock`).
- **`pose` with `reference` (singular, SDXL IP-Adapter):** Copies appearance into a posed figure (`weight`, `reference_stage`, `reference_fit`). On `image` use `references` (plural, Klein) or `loras`.

[Image workflows](../workflows/images.md) cover editing, colourways, delivery sizes and finishing.
[Visual choices](../VISUAL.md) covers engine and prompting evidence.
