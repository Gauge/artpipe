---
audience: caller
covers: [tools/artpipe/visual.py, tools/artpipe/whole_edit.py, tools/artpipe/remove_shared.py, tools/artpipe/edit_drafts.py, tools/artpipe/removal_drafts.py, tools/artpipe/own_model.py, tools/artpipe/pixel_edits.py, tools/artpipe/regions.py]
verified: 7752c897f
---
# Edit an existing picture
Read when: adding, replacing or changing something in a picture.

Run `./art describe edit` for fields and `./art route edit` to compare models. For object removal, follow the [removal guide](../REMOVALS.md).

## Add or replace one thing

1. Supply `input`, `keep_unchanged: true`, and `operation: "add"` or `"replace"`. Name the new object in `new_element`; for replacement, mark the old object with `element` or a source-pixel `box`. In `prompt`, state count, size, position, overlap, medium, light and what stays unchanged.
2. Drafts use the source model when it is known and supports the edit; otherwise they use Klein (`klein-4b`). A standard request generates two seeds. To compare wording, models or seeds, use `drafts` (`edit_model`, `prompt`, `seeds`) and omit top-level `prompt`. FLUX.3 requires an explicit choice (`edit_model: "flux3-klein"`) and has [licence conditions](../MODELS.md#swaps).
3. Compare numbered joins on `edit-sheet.png` against the source, checking nearby paint, shadows and overlap. Multiple Klein or FLUX.3 takes can still miss a placement or alter the wrong area; keep the source if none fits.

```json
{"goal":"edit","input":"input/still-life.png","operation":"add","keep_unchanged":true,"new_element":"blue ceramic cup","seed":17,"prompt":"Add one small blue ceramic cup on the table to the right of the plate. Match the soft light and brushwork. Keep the plate and background."}
```

## Select or correct a saved join

Pass the original `input`, `rejoin: "@RUN:STEP/changes.json"` and `pick` (sheet number or candidate ID from `edit-sheet.png`). A bare `pick` copies the saved join; adding corrections reuses that candidate's raw draft.

```json
{"goal":"edit","input":"input/still-life.png","operation":"add","keep_unchanged":true,"rejoin":"@RUN:STEP/changes.json","pick":2}
```

- When one draft has several candidate outlines, open `drafts/ID/sheet.png` and set `draft_choice` to a draft-local number, list or `"all"` (distinct from full-sheet `pick` numbers).
- If the finder missed the new object, supply a source-sized white-on-black `draft_mask`, or mark it with `box` or `points` (fresh search may need SAM 3; `outlines_from` reuses saved source outlines). Inspect `target_outline.png` and `target_mask.png` when present.
- Protect areas with `stays` and include attached changes with `goes_too` using candidate report IDs. For unnamed `operation: "edit"`, `#N` in `stays` drops a taken change and `#N` in `goes_too` restores an omitted change. Check `tight_join.png` if the join alters too much.

## Whole-picture edits

Without a selection or `keep_unchanged: true`, `edit` regenerates the full canvas. Use it for light or medium changes where drift is acceptable; review faces, objects and framing. See `./art describe edit` for sampling, pose and reference options, and [looklock](looklock.md) for consistent references.

## A garment put on in four views

Grown figures only, over their clothes. Run one `edit` per view with `keep_unchanged: true`, `operation: "add"`, and `input` set to that view:

1. Generate the front view first (three seeds). State the garment, its length and what stays visible (collar, sleeves, skirt), then pick one.
2. Generate back and side views with `references` set to only that chosen front view (two seeds). Describe garment length against the body and instruct the model to put the second image's garment onto the first image's figure.
3. Pass only the chosen front view in `references`; adding the back view as a third image produces duplicate figures.

List the garment first in [peel](../PEEL.md) with the original views in `without` to lift without regenerating, and use `--whole ID` where an arm covers it.

## Regional guidance

A regional mask maps to the full canvas: white guides, grey feathers, black excludes. Check `./art describe image`, `./art describe edit` or `./art describe pose` for supported fields.

Klein takes one `reference` or `control` per region (use separate regions for each) and can override the global prompt inside the mask; still name the subject in the global prompt if a guide is faint. SDXL uses masked IP-Adapter (`role`: `"appearance"` for style, `"subject"` for subject appearance) or ControlNet.

## Protected edits and colour without a model

A source-sized white-on-black `mask` selects pixels to edit; white in `protect` preserves pixels and grey feathers the blend. Review the change mask and protected areas. For boxed or named texture edits, see [repaint](repaint.md).

For a CPU colour pass, omit generation options. Entries in `recolor` apply in order; `preserve_luminance: true` keeps source shading. Inspect `outside-diff.png` and counts in `changes.json`.

```json
{"goal":"edit","input":"input/product.png","protect":"input/label.png","recolor":[{"name":"body","mask":"input/body.png","color":"#3680bc","preserve_luminance":true}],"seed":17}
```

Use [recolour](../../../tools/artpipe/capabilities/recolour/README.md) for palette remapping and whole-picture colour shifts.
