---
audience: caller
covers: [tools/artpipe/remove_shared.py, tools/artpipe/whole_edit.py, tools/artpipe/hidden_drafts.py, tools/artpipe/layer_fill_shared.py, tools/artpipe/removal_*.py, tools/artpipe/stay_shift.py]
verified: 48000f9b4
---
# Remove something from a picture
Read when: taking out an object and painting what it hid

## Mark the target

Use `goal: edit`, `operation: remove` and a target. The operation enables `keep_unchanged` for you. Use an object name in `element`, a source-pixel `box` or a mask in `remove_target`. Name the object in `element` when the mask or saved outline has no name.

On a crowded picture, start with `outline_only: true`. Compare `outline-preview.png` and the masks named in `removal.json`. For the next plan, omit `outline_only`, use the original picture, set `outlines_from: "@RUN:STEP/removal.json"` and mark the accepted outline with `remove_target: "#N"`. Set `stays` to the outlines or masks for things to protect. Add a box for a detail the finder missed.

## Draw what should remain

The draft uses the source model when it is known and supports removal. Klein is used for imports with no recorded model and where the source model does not fit. The plan says which model it chose. FLUX.3 requires an explicit choice such as `edit_model: "flux3-klein"` and has [licence conditions](MODELS.md#swaps). Use `./art describe edit` for fields and allowed model names.

In `behind`, describe what becomes visible. In `remove_belongs`, name attached parts, shadows or reflections that should leave with the target. Use `stays` for nearby things that should stay. If you supply `prompt`, give a complete instruction, including the intended pose of a kept hand if it was touching the removed object.

```json
{"goal":"edit","input":"input/still-life.png","operation":"remove","element":"brass lamp","seed":17,"show_target":"words","behind":"An uninterrupted pale wall and a wooden tabletop.","remove_belongs":["shadow of the lamp"],"stays":["ceramic cup"]}
```

A normal ask draws two seeds. To compare models or wording, put each ask in `drafts` and omit the top-level prompt. Each ask can supply `edit_model`, `prompt` or `seeds`. Use `show_target: words` for an unmarked source. A painted-hole draft uses the built instruction. Check the plan's draft settings before running.

## Review the answers

Open `removal-sheet.png`. One drawing can have a **Source base**, which pastes part of the drawing into original paint, and a **Draft base**, which can take a wider connected edit. Compare both against the source at full size and inspect small joints and thin lines at 200%. Check that the target is gone and that the nearby objects still make sense. A measurement that sees changed pixels can mistake a recoloured target for a removal.

The join can fit the drawing's tone to the source and take nearby matching flecks with the target. Check the `tone_drift` and `leaves` entries in `removal.json` for the fitting and nearby changes. The sheet can put a cleaner join first based on these changes and the neighbours it detects. The first answer can still leave a seam, lose a neighbour or retain the object. Check all answers before picking.

- **P** marks nearby paint a draft took. Look at `questions/P1.png` or the corresponding question number. Use `stays` to keep the place or `goes_too` to include it in the removal.
- **B** marks paint the source join put back. Check that it belongs in the cleared picture.
- **S** marks a shadow or reflection. Check whether it belongs to the removed thing. For an unnumbered patch, mark its box in `goes_too`.
- **D** marks a leftover speck that can be cleared. **F** and **M** flag possible changes to kept faces, hands or objects. Compare the pixels with the source before accepting.

Thin rods and banners can stay in every draft. If every drawing loses a neighbour, a rejoin can restore only the pixels already visible in the source. It cannot supply the neighbour's missing hidden part. If the target stayed, a neighbour was invented or lost, or the pose changed, use the fresh-draft command in the report and revise the instruction. Use [repaint](kinds/repaint.md) with `method: mend` for a small blemish in a join that gets the objects and pose right.

## Select or rejoin

If the joined candidate already works, use `@RUN:STEP/candidates/ID.png`. To select or correct it in another edit, use the original `input`, set `operation: remove`, set `rejoin` to the saved `removal.json`, and pass the sheet number or candidate ID as `pick`.

```json
{"goal":"edit","input":"input/still-life.png","operation":"remove","rejoin":"@RUN:STEP/removal.json","pick":"whole_1"}
```

For a numbered place to keep, add `stays: ["P1"]` using the ID from that run's sheet. Rejoining uses the saved drawing. The recorded answers carry forward. New staying names or boxes replace earlier ones, new `goes_too` entries add to earlier ones, and numbered answers take precedence. A rejoin with no changed answers is meant to reproduce the saved join. Inspect the result before delivery.

## Other removal work

For a person's rotating arms and limbs inside a scene, follow [people and joints](LAYERS.md#4-people-and-joints) in the scene guide. Use only the uncovered paint from a pose draft.

`layerwork` (whole, under, hidden), `layerfill` and `edit` removal share `edit_model`, `prompt` and `drafts`. The sheet names each model and wording. `steps`, `cfg`, `sampler`, `scheduler` and `negative` are unused for these drafts. For an execution failure, use `redraw: "failed"` with the saved `rejoin` (edit), `emptied` (layerwork) or `proposals` (layerfill). For the cover, parts and opening of `do=under`, run the step with only the failed ask.

Check a "moved" note for doubled edges. FLUX.3 draws sources above 1.5 megapixels smaller and brings them back to source size. Compare fine ink or pixel edges at output size.

To pick without drawing in the layers, use `pick` with `emptied` (layerwork) or `choose` with `proposals` (layerfill).
