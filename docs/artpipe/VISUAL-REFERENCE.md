---
audience: caller
covers: [tools/artpipe/edit_drafts.py, tools/artpipe/removal_drafts.py, tools/artpipe/visual.py, tools/artpipe/regions.py, tools/artpipe/model_profiles.py, tools/artpipe/drawing_defaults.py, tools/artpipe/contract.py]
verified: 7752c897f
---
# Prompting picture models
Read when: writing a prompt for a specific engine

Visual steps add no hidden default style or negative prompt; style and approved references come only from the brief or step fields. <!-- policy -->

- **Generation (`image`):** supply `prompt` and choose the model and its settings from the ranges that `./art route image` gives; there is no default. `anime` is for non-commercial, non-production use only. <!-- policy -->
  Run the selected `./art route image --way N` command to read its ranges and terms.

Explicit `"engine":"anime"` selects Anima, whose weights are restricted to non-commercial, non-production use even when lawful outputs may be used commercially. <!-- policy -->

See [Visual generation and editing](VISUAL.md#prompting-picture-models) for engine prompt facts, local-change wording and [Klein styles](VISUAL.md#styles-in-klein).
