---
audience: caller
covers: [tools/artpipe/edit_drafts.py, tools/artpipe/remove_shared.py, tools/artpipe/contract.py, tools/artpipe/steer.py, tools/artpipe/drawing_defaults.py]
verified: 48000f9b4
---
# Visual generation and editing
Read when: choosing how to generate, edit or repair a picture.

Start with [image workflows](workflows/images.md) to choose a goal and engine.
Run `./art describe KIND` for fields, then `./art plan` and `./art doctor --job JOB` for time and fit.
Pin a seed and retain accepted manifests.

Visual steps add no hidden default style or negative prompt; style and approved references come only from the brief or step fields. <!-- policy -->
- **Generation (`image`):** supply `prompt` and choose the model and its settings from the ranges that `./art route image` gives; there is no default. `anime` is for non-commercial, non-production use only. <!-- policy -->
Explicit `"engine":"anime"` selects Anima, whose weights are restricted to non-commercial, non-production use even when lawful outputs may be used commercially. <!-- policy -->

Use [edit](kinds/edit.md) to add or exchange a thing and the [removal guide](REMOVALS.md) to paint what a thing hid. Review the numbered joins before accepting one.

See the [prompting guide](VISUAL-REFERENCE.md) for engine-specific wording. See the step guides for [repair](kinds/repair.md), [pose](kinds/pose.md), [upscale](kinds/upscale.md), [tile](kinds/tile.md), [one element fixed](kinds/element-fixes.md), [one look kept](kinds/looklock.md), [icon sizes](kinds/icon.md).
