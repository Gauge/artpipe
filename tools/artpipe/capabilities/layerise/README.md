# layerise

Take a picture apart into whole, movable layers: things are lifted from front to back and what lies behind each is painted.

Read when: splitting a picture into movable layers with generated paint behind each front piece. Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) for the end-to-end workflow and [clothing and things worn or held](../../../../docs/artpipe/LAYERS.md#clothing-and-things-worn-or-held).

## Plan and run in rounds

Run [layerfind](../layerfind/README.md) first to preview outlines, check `questions/`, and name movable items in `elements` (set `only: true` when you named every movable item). Pass its accepted `tree.json` as `tree` and fix grouping or overlap order with `changes`:

```json
[
  {"add": "street_lamp", "say": "street lamp", "mask": "lamp.png"},
  {"join": ["rock_left", "rock_right"], "name": "rock"},
  {"split": "trees", "into": [{"name": "oak", "mask": "oak.png"}, {"name": "birch", "mask": "birch.png"}]},
  {"drop": "scrap"},
  {"set": "door", "parent": "house"},
  {"front": ["oak", "house"]}
]
```

```sh
./art plan '{"steps":[{"id":"scene","kind":"layerise","input":"input/still.png","only":true,"review_rounds":true,"formats":[],"seed":17,"elements":[{"name":"pot","say":"blue cooking pot","place":"left"}]}]}' --save split-scene
./art install --dry-run --job split-scene
```

Visible pixels stay exact and the resting composite matches the source within 1 of 255. Before painting, read `steps/order.txt` and `steps/before.txt` for overlap order and unnamed covers (including fingers over held objects). On a person, name the garment beneath a worn item with `over` (for example `{"say":"belt","over":"shirt"}`), or the worn item stays attached; use [the character workflow](../../../../docs/artpipe/SIX-STEPS.md) for what lies beneath innermost clothes. For a carried item that moves with its carrier, set `carried_by` on its `elements` row.

Set `review_rounds: true` to stop after generating each round's drafts before accepting anything. Inspect `review_round` in `report.json` (`lifted`, `moved` at 200%, and draft sheets in `steps/rounds/choice/`):

- **Draft choice:** Each draft offers a **Draft base** (`_draft_base`, default when unpicked, keeping connected changes and shade) and a **Source base** (ID without `_draft_base`). Resume the prior `steps/rounds/NN.json` checkpoint with `picks` (including each sheet's `sheet` sign).
- **Regenerate or roll back:** Use `again` with `say` (describe only the empty ground behind the item) or a new `seed` when no draft works, or `review_round.answer.back` to drop later rounds. When every draft invents a new object, the run stops even without `review_rounds`.
- **Unowned paint, shadows and new items:** Assign numbered leftover regions with `give_to` or `whose` (for `beside_THING_1` or shade marks `S1`, `S2`), or name a shadow's caster via `of` in the proposal or `shade` in `picks`. Add revealed items from `new` in `report.json` via `elements` on `resume`.
- **Single-layer redo:** Use `redo` with a finished `layerset` and `say` to regenerate only one failed hidden area. Wrong edges or missed objects need `changes` or `elements`, not another seed.

## Lift from an accepted removal

To lift one object removed by `edit` (`operation: "remove"`), pass `input` (before), `behind` (accepted candidate), `mask` (`candidates/<id>-removed.png` or `removed.png`), and optional `layer`. This writes `behind_plates/<layer>.png` and numbered opening candidates in `openings/<layer>.png` for [layerwork](../layerwork/README.md) `do=gaps`. Chain multiple garments by passing the previous `layerset` and its `layers/000_background.png` as `input`. Pass `over` (sheet numbers or words) to complete cloth beneath covers, and `pieces` with the sheet sign to answer `questions/pieces.png`.

## Shadows, moving parts and people

- **Shadows:** Rounds write a `rest_only: true` Multiply shadow layer that stays accurate only at rest. To attach a movable shadow (`moved_only: true`, hidden at rest), run [layershadow](../layershadow/README.md) (`engine: "joined_edit"` with `plain_plate`) and pass it in `shadow_layers`.
- **Moving parts:** Give a moving part `part_of` and `joint` (`turn`, `swing`, `hinge`, `slide`, `bend`, `scale_from`, or `rope`) in `elements`, plus `behind` describing the empty ground. Give every joint in the first request: a part added midway comes without one. Give points for a tuft of hair, which words do not outline. Inspect `moving/NAME_turned.png` at 200% for a second finger or strand in the paint beneath and a dark gap at the root of a bent strand. To adjust only joints without regenerating, resume the last round with just `name`, optional `part_of`, and `joint` in `elements`:

```json
[
  {"name": "leaf", "say": "door leaf", "part_of": "frame", "joint": {"kind": "hinge", "plane": [[766, 472], [766, 1279], [652, 1219], [652, 500]], "range": [-22, 60], "front": "rest"}},
  {"name": "boom", "part_of": "crane", "joint": {"kind": "turn", "at": [512, 440], "range": [-15, 15], "front": "rest"}},
  {"name": "stay", "part_of": "crane", "joint": {"kind": "rope", "at": [487, 205], "to": [995, 52], "tied": {"to": "boom"}}}
]
```
- **People in parts:** Lifted people split at joints automatically unless `parts` sets them to `"whole"`. Inspect `people/NAME_parts.png`, `people/NAME_drawings.png` and `people/NAME_turned.png`. Turns are aimed at up to 15 degrees each way; hidden shoulders or hips stay on the trunk until you specify `joint`, and under-joint paint is plain cloth meant for turning rather than hiding the limb.

## Figure profiles and limits

Setting `profile: "coarse"` or `"rig"` runs the figure-profile chain (`layerfind`, `layeredge`, `layerorder`, `layershadow`, `layerfill`, `layerclean`, `layerexport`) with one shared background plate behind the figure; inspect every stage under `steps/`. `matte: "pixelmatte"` targets hair, fur and thin lines, requires 15 GiB free main memory, often fails on lace, nets, sheer cloth and hard edges, and must not be used on canvas-filling layers.

Busy scenes can tear nested parts or lose thin details (whiskers, railings, nets, lace, lattices). Always inspect each layer alone over a contrasting colour and moved over the new ground.

## Review

Open layers.psd or the layers folder: look at each layer alone and at what lies under it, move it as far as you need, then read `open` in report.json. Paint again with `redo` only what failed.

Run `./art describe layerise --full` for fields, defaults, outputs and requirements.
