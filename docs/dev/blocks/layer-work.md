---
audience: dev
covers: [tools/artpipe/layer_work.py, tools/artpipe/capabilities/layerwork/, eval/artpipe/test_layer_work.py]
verified: f4ca6e35a
---
# Block: work on one layer
Read when: adding a single-layer operation or changing what `layerwork` allows.

`layer_work.run(layers, picture, do, name, ...)` runs one action from `PLACES` on a finished `LayerSet` and returns `(LayerSet, report)`. Capability `layerwork` wraps it and writes `look.png` and `look.txt`. The caller picks each step; there is no automatic chain. `missing(do)` reports unavailable modules at plan and run time.

- **Actions (`PLACES` / `CALLS`):** `apart` (`layer_apart`, swap), `eyewear` (`layer_own`, aperture mask), `creature` (`part_creature`, swap), `clear` (`layer_clear`, swap keeping glass name), `give` (caller `piece`, swap), `whole` (`layer_rounds.whole_thing`, lift+lay/set), `hidden` (`layer_rounds.redo`, scene-wide hidden repaint), `under` (`joint_under.run_joint`), `gaps` (`layer_gaps.exact`), `shadow` (`layershadow`), `give_to` (`layer_own`, reassign mis-owned pixels to another layer by point, box, piece or mask), `back` (`put_back` via `provenance` / `before`).
- **Return modes:** `swap` replaces one layer with several matching combined visibility within two levels (group keeps joint/motion/carrier and `made` marks); `lay` paints only under covering layers within `REST` (`0.4` levels; `KEPT = 0.5`, `COVERED = 0.05`); `set` returns `(set, changed_names)`.
- **`whole` vs `hidden`:** Both share `layer_rounds.lift`. `whole` peels named covers front-to-back (`layer_fill_shared`, `draft_join`), writes `candidates.png`, finds target/`neighbours`/`include`/`exclude`/`openings` in one search, refines via `cutout.dual_matte`, and accepts `give_to`, `pixel_art`, `pick`/`places`, and `emptied=`. `hidden` repaints hidden areas scene-wide.
- **Invariants & recovery:** `check` verifies untouched layers byte-for-byte, rows, order, `validate`, `layer_tree.problems` and `rest_error`; failures return `Refused` keeping the input set. `along` joins fragments first; modules receive the layer on its surrounding picture to prevent black-edge bleed.

To add an action: add one entry in `PLACES`, one handler in `CALLS` returning `("swap", set, tree)`, `("lay", rgba, made, ways)` or `("set", set, changed_names)`, and a stand-in unit test.
