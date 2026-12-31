# partsplit

Split one figure into whole parts that can move without leaving rims behind, and say what moves with what and where it turns.

Read when: splitting a figure into clean, movable parts with parents, joints and front/back strata for [layeredge](../layeredge/README.md), [layerorder](../layerorder/README.md), [cutoutrig](../cutoutrig/README.md) or [turn3d](../turn3d/README.md). Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) for whole scenes.

## Split a figure

Pass `input` and **exactly one** of `mask` (white-on-black or alpha figure mask; requires `parts` or `body`) or `elements` (`elements.json` or `parts.json`; set `element` when several exist; omitting both `parts` and `body` cleans existing part rows on the processor).

```sh
# Using a built-in body tree
./art plan '{"steps":[{"id":"split","kind":"partsplit","input":"input/character.png","mask":"input/mask.png","body":"person","detail":"limbs"}]}' --save split-person
# Using explicit part names and phrases
./art plan '{"steps":[{"id":"split","kind":"partsplit","input":"input/creature.png","mask":"input/mask.png","parts":["head","wing","tail"],"phrases":{"wing":"feathered wing"}}]}' --save split-parts
```

- **Built-in trees (`body`):** `person`, `quadruped`, `bird`, `robot`, or `generic` (cannot be combined with `parents` or `head_things: false`). `parts` trims the tree; `detail` (`limbs`, `joints`, or `fine`) controls cut depth (pieces cut only when two cues agree; skipped parts appear in `report.parts`).
- **People, held items and crowds:** `held: true` (default) adds items held in hands or worn on straps (moving with one hand, or with the body for two hands/straps; adds one extra SAM 3 load per person). Optional `keypoints` supplies source-canvas poses for `body: "person"`. Set `figures` (`1..12`, requires `parts` or `body`, cannot combine with `sides`) to split additional people (`NAME_2_*`); `report.crowd` lists skipped boxes.
- **Strata and overrides:** hair, capes and scarves crossing in front of and behind the body split into `NAME_front` and `NAME_back`. Override with `sides` (`{"hair":{"front":[[x,y]],"back":[[x,y]]}}`, requires `figures: 1`) or add `depth: true` (GPU Depth Anything V2 Small).
- **Outputs and handoffs:** writes `elements.json`, `masks/`, `tree.json` (pass to [layerexport](../layerexport/README.md) as `pivots`), and `preview.png`. Hidden areas are not filled; run [layerfill](../layerfill/README.md) afterwards. Optional second-opinion people parsers are manual installs (see `./art licenses`); SAM 3 runs without them.
- **Limits:** arms, shoulders and crossed arms are hardest on people; robots and animals are less reliable; parts under 10 px, whiskers and claws over busy backdrops can remain unsplit. Check `report.findings` and `report.strata`.

## Review

Turn each part of tree.json about its joint: nothing of it may stay on a neighbour. Check report.strata where hair or cloth meets the body.

Run `./art describe partsplit --full` for fields, defaults, outputs and requirements.
