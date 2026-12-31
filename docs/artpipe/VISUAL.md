---
audience: caller
covers: [tools/artpipe/edit_drafts.py, tools/artpipe/remove_shared.py, tools/artpipe/removal_drafts.py, tools/artpipe/visual.py, tools/artpipe/regions.py, tools/artpipe/contract.py, tools/artpipe/steer.py, tools/artpipe/flow.py, tools/artpipe/model_profiles.py, tools/artpipe/drawing_defaults.py, workflows/artpipe/tuning/]
verified: 7752c897f
---
# Visual generation and editing
Read when: choosing how to generate, edit or repair a picture, writing prompts or reading model evidence.

Start with [image workflows](workflows/images.md) to choose a goal and engine. Run `./art describe KIND` for fields, then `./art plan` and `./art doctor --job JOB` for time and fit. Pin a seed and retain accepted manifests.

Visual steps add no hidden default style or negative prompt; style and approved references come only from the brief or step fields. <!-- policy -->
- **Generation (`image`):** supply `prompt` and choose the model and its settings from the ranges that `./art route image` gives; there is no default. `anime` is for non-commercial, non-production use only. <!-- policy -->
  Run the selected `./art route image --way N` command to read its ranges and terms.
Explicit `"engine":"anime"` selects Anima, whose weights are restricted to non-commercial, non-production use even when lawful outputs may be used commercially. <!-- policy -->

Use [edit](kinds/edit.md) to add or exchange a thing and the [removal guide](REMOVALS.md) to paint what a thing hid. Review the numbered joins before accepting one. See the step guides for [repair](kinds/repair.md), [pose](kinds/pose.md), [upscale](kinds/upscale.md), [tile](kinds/tile.md), [one element fixed](kinds/element-fixes.md), [one look kept](kinds/looklock.md) and [icon sizes](kinds/icon.md).

## Prompting picture models

Read `prompt_facts` in `./art describe image` or `./art describe repair` for how each engine reads prompts and which controls it accepts. Distilled Klein takes neither `cfg` (classifier-free guidance) nor `negative`; Klein Base and Stable Diffusion XL (`sdxl`) take both.

For an addition or replacement, state count, relative size, position, overlap and lighting. For a removal, describe what becomes visible and what stays.

## Styles in Klein

Name the subject and visible medium qualities. On a plain Klein still brief from words with `subject_group` and no `look`, `input` or reference fields, tuned standalone style names expand into longer wording (`./art route image --full`).

- **Stained glass:** flat pieces of coloured glass joined by thick black lead lines.
- **Low-poly:** few large flat-shaded triangles, hard edges, named colours and plain faces (works better on a small subject than a wide landscape).
- **Paper collage:** flat pieces of coloured paper, cut edges and stacked layers.

Paper and glass effects can mix with painted textures. Watch for invented signatures in painted styles; [textblock](kinds/textblock.md) helps with marked signatures, subject to visual review.

## What the picture model evidence covers

`./art route image` pairs evidence with licences and machine fit:

- `hard_construction`: exact counts, joins and overlaps across eight construction briefs; does not predict portraits, hands, style or low-rank adapter (LoRA) quality.
- `liked`: setting ranges observed in liked public pictures; starting values to try, not guarantees for your prompt.
- `tested`: settings from local runs; compare the stated style, task and limits to your brief.

Krea 2 and Klein followed detailed construction prompts more often than the tested Stable Diffusion XL community checkpoints, which can match a look while dropping required props or counts. Lettering can fail even on strong drafts; read rendered words back or add typography separately.

Check licence terms before commercial use. Krea 2 allows commercial use only below $1 million in gross revenue over the last twelve months including affiliates, requires content filtering or human review, and requires artificial intelligence disclosure where law requires. WildCardX permits no commercial pictures and no derivatives or redistribution. See [Models](MODELS.md) for comparing profiles, licences, weight sizes and fit.
