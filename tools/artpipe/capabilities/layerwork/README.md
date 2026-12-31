# layerwork

Do one piece of work on one layer of a finished set and leave everything else as it is.

Read when: fixing or completing one layer in an existing layer set without altering the rest of the stack. Follow the [layer workflow](../../../../docs/artpipe/LAYERS.md) for full-scene splitting.

## Modes

Choose one mode in `do` alongside `layerset`, `input` (original picture), and `layer`:

- `whole`: peel named or detected `covers` off the picture and complete the hidden layer (or pass `piece` + `behind` + `covers` to restore covers over a layer set already found on an accepted removal).
- `hidden`: regenerate hidden paint on one layer.
- `under`: complete hidden paint, limb cap, or opening interior behind a moving joint; see [painting behind a joint](../../../../docs/artpipe/JOINT-UNDER.md).
- `gaps`: open background gaps inside a layer (such as spokes or railings) without altering solid areas.
- `eyewear`: transfer paint seen through clear lenses to `layer: "head"` using `eyewear`, `eyewear_mode: "clear"` and `lens_mask` (or `eyewear_mode: "dark"` to keep lenses whole).
- `shadow`: lift the layer's cast shadow off the ground.
- `give`: replace `layer` with a finished `piece` layer set (its name becomes the group keeping its joint and motion).
- `give_to`: reassign mis-owned pixels (`[{to, point|points|box|boxes|piece|mask, from?, tolerance?}]`).
- `back`: restore `layer` from an earlier `before` layer set while keeping work done on other layers.

Work is refused with the input set untouched if another layer would change, replacement pieces do not match the layer, or the resting composite shifts by more than 1 of 255.

## Staged drafts (`whole`, `hidden`, `under`)

Use `stop_at: "drafts"` to generate drafts and pause before modifying the set. For multiple parts, batch their `stop_at: "drafts"` steps in one job from the same `layerset` so the edit model loads once (`model_loads` in the plan), inspect every `candidates.png`, then finish them sequentially using `emptied` and `pick` without regenerating:

```sh
./art plan '{"steps":[{"id":"wheel","kind":"layerwork","do":"whole","layer":"wheel","covers":["crate"],"layerset":"set/layerset.json","input":"input/still.png","stop_at":"drafts","seed":17},{"id":"door","kind":"layerwork","do":"whole","layer":"door","covers":["ladder"],"layerset":"set/layerset.json","input":"input/still.png","stop_at":"drafts","seed":17}]}' --save draft-parts
./art plan '{"steps":[{"id":"wheel","kind":"layerwork","do":"whole","layer":"wheel","covers":["crate"],"layerset":"set/layerset.json","input":"input/still.png","emptied":"@RUN:wheel/work/whole/peel_state.json","pick":"whole_2","seed":17},{"id":"door","kind":"layerwork","do":"whole","layer":"door","covers":["ladder"],"layerset":"@wheel","input":"input/still.png","emptied":"@RUN:door/work/whole/peel_state.json","pick":"whole_1","seed":17}]}' --save finish-parts
```

Saved draft states live in `work/whole/peel_state.json` (`whole`), `work/hidden/peel_state.json` (`hidden`), or `work_behind/peel_state.json` (`under`, where `pick` uses `{"behind":"whole_1"}`). Without `stop_at` and `pick`, drafted modes auto-pick and mark the result `not looked at`. Use `cover_preview: true` with `do=whole` to inspect `covers_sheet.png` on the processor before setting `leave_covers`. Use `edit_model`, `prompt`, `drafts`, and `redraw: "failed"` as documented in [removal drafts](../../../../docs/artpipe/REMOVALS.md). If an earlier finished layer changed the area of a later saved draft, `look.txt` warns you to regenerate it.

For `do=whole`, exclude bleed-through spots with `exclude` or `openings`, move other objects' pixels with `give_to`, and note that new paint behind a cover below the target becomes `NAME_back`. For pixel art, every cell has one owner; if a patterned photo triggers pixel-art detection (`pixel_cells`), pass `pixel_art: false`.

## Opening gaps (`do=gaps`)

`do=gaps` only opens areas and leaves hairline details intact. Uncertain regions stay solid and are numbered on `openings/NAME.png` (places without a solid cutout first, then a divider, then solid-cutout places). Inspect before answering, then open them on the processor with `places` such as `{"ALL":"drop","P3":"keep"}` or ranges (`{"P1-P25":"drop","P3,P7":"keep"}`; single numbers beat ranges). Use default Way A (`cutout`) for plain openings (spokes, railings, ladders), optionally compare Way C (`one_draft`) via `compare: true`, and leave fine nets, lace, filigree and dense lattices unopened (record why).

```sh
./art plan '{"steps":[{"id":"open","kind":"layerwork","do":"gaps","layer":"wheel","layerset":"set/layerset.json","input":"input/still.png","places":{"ALL":"drop","P3":"keep"}}]}' --save open-gaps
```

## Review

Look at look.png: every piece whole and clean on its ground, nothing left out, movement at the right place. look.txt says the same in words.

Run `./art describe layerwork --full` for fields, defaults, outputs and requirements.
