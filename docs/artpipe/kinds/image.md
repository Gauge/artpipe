---
audience: caller
covers: [tools/artpipe/steer.py, tools/artpipe/choice.py, tools/artpipe/model_profiles.py, tools/artpipe/drawing_defaults.py]
verified: 7752c897f
---
# Plan a picture
Read when: generating a still from words

The first result is a draft: read [how a picture is made](../workflows/how-a-picture-is-made.md) before starting.

Run `./art route image` for model choices and fit. Run the chosen `./art route image --way N` for setting ranges and terms. `./art route image --full` has construction scores and costs. Use `./art describe image` for a starter plan or `./art describe image --full` for the complete schema and evidence. Supply `goal`, `prompt`, a pinned `seed`, a model and its settings. `size` is the generation canvas (multiples of 16, at least 64) and `deliverable_size` is the finished size.

There is no default model, universal ranking or default settings. `hard_construction` measures eight construction briefs (one or two pictures per brief and model) and does not predict portraits, hands, styles or low-rank adapters (LoRAs); see [model evidence](../VISUAL.md#what-the-picture-model-evidence-covers). Each route choice lists `set`, `liked` (setting ranges from liked public pictures) and `tested` (local runs). Pick values for `steps`, `cfg`, `sampler`, `scheduler` and `size` where supported; out-of-range values still run with a one-line plan note. Omitting the model or settings returns the choice list or open ranges from `./art plan` instead of a job.

Check `licence` and `commercial` before commercial or production work. Put exact words in `prompt` for lettering and verify rendered text (or add lettering separately). Request a plain backdrop for sprites. Inspect at 100%: revise wording on broad failures, or change model or apply a masked edit for one wrong part.

`variants` requests separate seeded takes; check [clean-up and size](../workflows/images.md#clean-up-and-size) before adding finishing options. Goal `pixel` generates a pixel-style picture (usually 1024 px), not a real pixel grid; for a true grid run [cutout](cutout.md) then [pixelize](pixelize.md).

## Following a line drawing

- **Whole picture:** pass the drawing as `input` to `kind: edit` and inspect for moved or missing outlines.
- **`regions` with `control` on `klein`:** set `strength` around 3 (at default 1 the guided subject can fade).
- **`regions` with `control` on `sdxl`:** name the subject in the global prompt too, or it can drop out.

## Matching a style or character

- **`references` (`klein`):** influences subject and style; state which traits to match and check for unwanted carryover.
- **`loras`:** applies a style or character LoRA matching the model family (`./art route loratrain` to train one).
- **`look` (`looklock.json`):** reuses an approved model, LoRAs, seed and references (`./art route looklock`).
- **`pose` with singular `reference` (Stable Diffusion XL Image Prompt adapter):** copies appearance into a posed figure (`weight`, `reference_stage`, `reference_fit`).

See [image workflows](../workflows/images.md) and [visual choices](../VISUAL.md).
