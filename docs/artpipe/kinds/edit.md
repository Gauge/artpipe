---
audience: caller
covers: [tools/artpipe/visual.py, tools/artpipe/whole_edit.py, tools/artpipe/remove_shared.py, tools/artpipe/edit_drafts.py, tools/artpipe/removal_drafts.py, tools/artpipe/own_model.py, tools/artpipe/pixel_edits.py, tools/artpipe/regions.py]
verified: 48000f9b4
---
# Edit an existing picture
Read when: adding, replacing or changing something in a picture

Use `./art describe edit` for fields and `./art route edit` to compare ways. For removal, follow the [removal guide](../REMOVALS.md).

## Add or replace one thing

1. Supply `input`, set `keep_unchanged: true` and choose `operation: add` or `replace`. Name the desired thing in `new_element`. For replacement, mark the old thing with `element` or a source-pixel `box`. In `prompt`, specify count, size, position, overlap, style and light.
2. The draft uses the source model when it is known and supports the edit. Otherwise it uses Klein. A normal ask draws two seeds. To compare wording, models or seeds, use `drafts` and put each prompt and optional `seeds` inside its entry. Omit the top-level prompt when using `drafts`. FLUX.3 requires an explicit choice such as `edit_model: "flux3-klein"` and has [licence conditions](../MODELS.md#swaps).
3. Compare the numbered joins on `edit-sheet.png`. Compare the new thing against the source and check nearby paint, shadows and overlap. The proposal is a draft. Several Klein takes can all miss a difficult placement or alter the wrong thing. FLUX.3 can also fail. Keep the source when none meets the brief.

Replace the input path with your file. This brief adds one ceramic cup to an existing still life.

```json
{"goal":"edit","input":"input/still-life.png","operation":"add","keep_unchanged":true,"new_element":"blue ceramic cup","seed":17,"prompt":"Add one small blue ceramic cup on the table to the right of the plate. Match the soft light and brushwork. Keep the plate and background."}
```

## Select or correct a saved join

Use the original input. Set `rejoin` to `@RUN:STEP/changes.json` and `pick` to the number or ID on `edit-sheet.png`. A pick alone copies the saved join. With new answers it reuses that candidate's raw draft and applies your corrections.

```json
{"goal":"edit","input":"input/still-life.png","operation":"add","keep_unchanged":true,"rejoin":"@RUN:STEP/changes.json","pick":2}
```

- If one draft has several possible new outlines, open its `drafts/ID/sheet.png`. Use `draft_choice` for an outline number, list of numbers or `"all"`. These numbers are local to that draft and differ from the `pick` numbers on the full sheet.
- If the finder missed the new thing, supply a source-sized white-on-black `draft_mask`, or mark the area with a `box` or `points`. A fresh outline search may need SAM 3. Reuse saved source outlines with `outlines_from`. Where present, `target_outline.png` shows the selection and `target_mask.png` the wider join area.
- Keep areas with `stays` and bring in an attached change with `goes_too`. Use the IDs in the candidate report. For an unnamed `operation: edit`, a `#N` in `stays` drops a numbered taken change, and a `#N` in `goes_too` restores a numbered change that was left out. Review `tight_join.png` when available if the initial join changes too much.

## Whole-picture edits

An edit without a selection or `keep_unchanged: true` redraws the canvas. Use it for a change of medium or light when some drift is acceptable. Review faces, objects and framing. `./art describe edit` lists sampling, pose and reference controls. For a consistent set of references, see [looklock](looklock.md).

## A garment put on in four views

Grown figures only, over their clothes. One `edit` per view with `"keep_unchanged": true`, `"operation": "add"`, `input` the figure in that view.

1. Front first, three seeds. Say the garment, its length and what stays seen (collar, sleeves, skirt). Take one.
2. Back and sides with `"references": [the chosen front]`: "The first picture shows a woman, seen exactly from behind. The second picture shows the same woman from the front in a long waistcoat. In the first picture she now wears this waistcoat." Name the length by the body. Two seeds.
3. Do not add the back as a third picture: all 6 sides tried so showed two or three figures. With the front alone 14 of 14 showed one.

Then list the garment as the first layer of [peel](../PEEL.md) with the pictures from before under `without`: it is lifted without another drawing, and `--whole ID` drafts what an arm covers.

## Regional guidance

A regional mask maps to the full output canvas. White guides, grey feathers and black excludes. See `./art describe image`, `./art describe edit` or `./art describe pose` for the engine's supported inputs.

Klein takes a local reference or control image and can replace the global prompt inside that region. Name the subject in the global prompt as well if a guide has faint or missing content. SDXL uses masked IP-Adapter for references or ControlNet for prepared pose, depth or edge maps. With SDXL, use reference role `appearance` for style or `subject` for subject appearance.

## Protected edits and colour without a model

A source-sized white-on-black `mask` selects pixels to edit. White in `protect` preserves pixels. Grey feathers the edit. When preserving the original canvas, review the change mask and the protected surroundings. For a box or named texture change see [repaint](repaint.md).

For a CPU colour pass, omit generation options. Later entries paint over earlier ones. `preserve_luminance` keeps the source luminance while changing its colour. Inspect `outside-diff.png` and the counts in `changes.json`.

```json
{"goal":"edit","input":"input/product.png","protect":"input/label.png","recolor":[{"name":"body","mask":"input/body.png","color":"#3680bc","preserve_luminance":true}],"seed":17}
```

Use [recolour](../../../tools/artpipe/capabilities/recolour/README.md) for palette remapping and whole-picture colour changes.
