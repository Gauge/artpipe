---
audience: caller
covers: [tools/artpipe/remove_shared.py, tools/artpipe/whole_edit.py, tools/artpipe/hidden_drafts.py, tools/artpipe/layer_fill_shared.py, tools/artpipe/removal_*.py, tools/artpipe/stay_shift.py]
verified: 7752c897f
---
# Remove something from a picture
Read when: taking out an object and painting what it hid.

## Mark the target

Use `goal: edit`, `operation: remove` (which enables `keep_unchanged` automatically) and a target: an object name in `element`, a source-pixel `box` `[x0, y0, x1, y1]`, or a mask or outline in `remove_target`. Also set `element` when `remove_target` has no name.

On crowded pictures, run `outline_only: true` first and inspect `outline-preview.png` and `removal.json`. Then omit `outline_only`, keep the original `input`, set `outlines_from: "@RUN:STEP/removal.json"`, select the target with `remove_target: "#N"`, protect neighbours in `stays`, and add a box for missed details.

## Generate what should remain

Drafts use the source model when it is known and supports removal; otherwise they use Klein (`klein-4b`). The plan shows the chosen model. FLUX.3 requires an explicit choice such as `edit_model: "flux3-klein"` and has [licence conditions](MODELS.md#swaps). Run `./art describe edit` for fields and model names.

Describe what becomes visible in `behind`, attached parts, shadows or reflections to remove in `remove_belongs`, and protected neighbours in `stays`. A custom `prompt` replaces the built instruction (`behind` is still required beside `prompt`); include the intended pose of a kept hand that touched the target.

```json
{"goal":"edit","input":"input/still-life.png","operation":"remove","element":"brass lamp","seed":17,"show_target":"words","behind":"An uninterrupted pale wall and a wooden tabletop.","remove_belongs":["shadow of the lamp"],"stays":["ceramic cup"]}
```

A standard request generates two seeds. To compare models, wording or seeds, list entries in `drafts` (`edit_model`, `prompt`, `seeds`) and omit top-level `prompt`. Use `show_target: "words"` for an unmarked source; `show_target: "hole"` uses the built instruction on a painted hole and rejects a custom `prompt`. Check draft settings in the plan before running.

## Review the answers

Open `removal-sheet.png`. Each draft can yield a **Source base** (pasting the fill into original paint) and a **Draft base** (keeping wider connected edits). Compare both against the source at 100%, and inspect joints and thin lines at 200%. Confirm the target is gone and neighbours stay intact; changed pixels alone can be a recoloured target.

Check `tone_drift` and `leaves` in `removal.json`. Inspect all candidates before picking, even when a cleaner join ranks first.

- **P**: nearby paint taken by a draft (`questions/P1.png`); answer with `stays` or `goes_too`.
- **B**: source paint restored by the join; confirm it belongs.
- **S**: shadow or reflection; pass unnumbered patches as boxes in `goes_too`.
- **D**: leftover speck. **F**: changed kept face or hand on a draft base. **M**: missing source object on a draft base. Compare against the source before accepting.

Thin rods and banners can persist across drafts. Rejoining restores only source-visible pixels, never hidden parts of a lost neighbour. If the target remains, a neighbour is invented or lost, or a pose shifts, use the report's fresh-draft command with revised wording. For a small blemish on a clean join, use [repaint](kinds/repaint.md) with `method: mend`.

## Select or rejoin

Reuse `@RUN:STEP/candidates/ID.png` if already good. Otherwise pass the original `input`, `operation: remove`, `rejoin: "@RUN:STEP/removal.json"` and `pick` (sheet number or ID):

```json
{"goal":"edit","input":"input/still-life.png","operation":"remove","rejoin":"@RUN:STEP/removal.json","pick":"whole_1"}
```

Add sheet marks such as `stays: ["P1"]` or `goes_too: ["S1"]` to adjust the join from saved drafts. Prior answers carry forward: new `stays` names or boxes replace earlier ones, new `goes_too` entries add to earlier ones, and numbered mark answers override earlier answers for that mark. Inspect the result before delivery.

## Shared removal drafts and limits

For rotating limbs on a person, see [people and joints](LAYERS.md#4-people-and-joints) and use only uncovered paint from a pose draft.

`layerwork` (`whole`, `under`, `hidden`), `layerfill` and `edit` removal share `edit_model`, `prompt` and `drafts`; sampling and size overrides (`steps`, `cfg`, `sampler`, `scheduler`, `negative`, `denoise`, `loras`, `size`, `width`, `height`) are unused. On model failure, rerun with `redraw: "failed"` (omitting `edit_model`, `prompt` and `drafts`) beside `rejoin` (`edit`), `emptied` (`layerwork`) or `proposals` (`layerfill`). For `do=under` cover, part or opening failures, rerun only the failed ask.

Check any "moved" note for doubled edges. `flux3-klein` scales sources above 1.5 megapixels down and back to source size; inspect fine ink or pixel edges at output size. To pick saved drafts in layers without generating, pass `pick` with `emptied` (`layerwork`) or `choose` with `proposals` (`layerfill`).
