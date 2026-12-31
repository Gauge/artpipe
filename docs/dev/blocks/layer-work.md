---
audience: dev
covers: [tools/artpipe/layer_work.py, tools/artpipe/capabilities/layerwork/, eval/artpipe/test_layer_work.py]
verified: 4f35f1ff4
---
# Block: work on one layer
Read when: joining a new piece that improves single layers, or changing what `layerwork` allows

`layer_work.run(layers, picture, do, name, ...)` does one piece of work on one layer of a finished set and returns a new set with a
report. The kind `layerwork` wraps it and writes `look.png` and `look.txt`. The calling agent picks the work and its order; there is no chain.

| `do` | Module | Way in |
|---|---|---|
| `apart` | `layer_apart` | `swap` |
| `eyewear` | `layer_own` | Opens clear lenses over the whole head using the caller’s aperture mask. |
| `creature` | `part_creature` | `swap` |
| `clear` | `layer_clear` | `swap`, the glass keeps its name |
| `give` | none, the caller's `piece` | `swap` |
| `whole` | `layer_rounds.whole_thing` | `lift` + `lay`/`set` |
| `hidden` | `layer_rounds.redo` | the module's set |
| `under` | `joint_under.run_joint` | the module's set |
| `gaps` | `layer_gaps.exact` | openings move to the layer behind |
| `shadow` | the kind `layershadow` | the module's set |
| `back` | none | `put_back` |

A module that is not in this version is named by `missing(do)`, when planning and when running.

- **`swap`**: several layers take the place of one. Together they must show and hide what it did, within two levels (two rounded
  opacities); hidden paint counts as well. The name becomes their group and keeps joint, movement and carrier. If one piece has the
  layer's own name, it goes on as the layer and the others lie beside it. Paint noted in `made` stays noted.
- **`lay`**: paint goes only where other layers cover the place. Under a soft edge it moves from what shows there towards its own colour
  no further than `REST` allows, so the edge has no gap and the picture stays.
- **`whole` (`layer_rounds.whole_thing`)**: peels covers in front of the layer front-to-back out of the whole picture via `layer_fill_shared` and `draft_join`, runs through `layer_rounds.lift` (measuring the cover rim in the picture itself and closing non-ground interior holes behind covers), puts all emptied candidates on a 1:1 `candidates.png` sheet, finds the target and its `neighbours`/`include`/`exclude`/`openings` in ONE search, and refines edges with `cutout.dual_matte`. The caller can pass `give_to`, `pixel_art`, `pick`/`places`, and `emptied=` to re-pick or refine without a new fill. Numeric checks stay notes.
- **What `hidden` (`layer_rounds.redo`) can do alongside `whole` (`layer_rounds.whole_thing`)**: both share `layer_rounds.lift`; `whole` completes one bounded foreground or midground thing behind named covers with caller outline controls, while `hidden` repaints hidden areas across the scene or background plate in scene-wide rounds.
- **`check`** runs after everything: other layers byte for byte, their rows, the order, `validate`, `layer_tree.problems`, and
  `rest_error` against the picture. What fails is `Refused` with the reason, and the caller keeps the old set.
- **Again**: the set that came in is unchanged, so the same step with other words does it over. After later work on other layers,
  `before` (an earlier state) brings back only this layer. The set's `provenance` notes each work, and `put_back` reads it.
  `along` joins other layers to it first; one thing is often found in several useless pieces.
- A module sees the layer's colour with the picture around it. A bare cut-out is black beside its edge, and that bled into the glass.

Measured on a processor without a card, `shadow` with `finder=cpu` and then `back`, on two saved sets of 1216x832 with 46 and 77 layers:
21 and 42 s for the shadow, 4 and 5 s for `back`, at most 2,080 and 2,283 MiB of memory for the whole run and 19 MB on disk. The manifest
keeps 8,192 MiB, because `shadow` with SAM 3 goes through `layershadow`, which states that much. Work on the card is not measured.

To add a piece: one line in `PLACES`, one function in `CALLS` that returns `("swap", set, tree)`, `("lay", rgba, made, ways)` or
`("set", set, changed names)`, and one test with a stand-in.
