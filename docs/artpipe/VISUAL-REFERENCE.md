---
audience: caller
covers: [tools/artpipe/edit_drafts.py, tools/artpipe/removal_drafts.py, tools/artpipe/visual.py, tools/artpipe/regions.py, tools/artpipe/model_profiles.py, tools/artpipe/drawing_defaults.py, tools/artpipe/contract.py]
verified: 48000f9b4
---
# Prompting picture models
Read when: writing a prompt for a specific engine

Visual steps add no hidden default style or negative prompt; style and approved references come only from the brief or step fields. <!-- policy -->

- **Generation (`image`):** supply `prompt` and choose the model and its settings from the ranges that `./art route image` gives; there is no default. `anime` is for non-commercial, non-production use only. <!-- policy -->

Explicit `"engine":"anime"` selects Anima, whose weights are restricted to non-commercial, non-production use even when lawful outputs may be used commercially. <!-- policy -->

## Engine prompt facts

Read `prompt_facts` in `./art describe image` or `./art describe repair` for the engine you choose. It says how the model reads prompts and which controls it takes. For example, distilled Klein takes neither `cfg` nor `negative`. Klein Base and SDXL have versions that take both.

## Prompts for local changes

For an addition or replacement, state count, relative size, position, overlap and lighting. For a removal, describe what becomes visible and what stays. [Edit](kinds/edit.md) and [removal](REMOVALS.md) show where to put these instructions and how to compare drafts.

## Styles in Klein

Name the subject and the visible qualities of the medium. With `subject_group` on a Klein still brief, some style names expand into longer wording. See `./art route image --full` for the available groups and wording.

| For this look | Describe these visible details |
|---|---|
| Stained glass | Flat pieces of coloured glass joined by thick black lead lines |
| Low-poly | Few large flat-shaded triangles, hard edges, named colours and plain faces |
| Paper collage | Flat pieces of coloured paper, cut edges and stacked layers |

Low-poly wording works better on a small subject than on a wide landscape. Paper and glass effects can mix with painted textures. Look for invented signatures in painted styles. [Text recognition and removal](kinds/textblock.md) can help with a marked signature, but the repair needs visual review.

[Models](MODELS.md) explains how to compare profiles, licences, weight sizes and fit.
