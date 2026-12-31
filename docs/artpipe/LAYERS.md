---
audience: caller
covers: [tools/artpipe/layer_steps.py, tools/artpipe/layer_rounds.py, tools/artpipe/layer_stops.py, tools/artpipe/layer_answers.py, tools/artpipe/layer_added.py, tools/artpipe/layer_garment.py, tools/artpipe/layer_held.py, tools/artpipe/layer_people.py, tools/artpipe/layer_things.py, tools/artpipe/part_make.py, tools/artpipe/layer_receiver.py, tools/artpipe/layer_motion.py, tools/artpipe/capabilities/layerise/, tools/artpipe/capabilities/layerfind/, tools/artpipe/capabilities/layerfill/, tools/artpipe/capabilities/layerwork/, tools/artpipe/capabilities/layerexport/, tools/artpipe/capabilities/line_split/]
verified: 3134dfa20
---
# Taking a picture apart into layers
Read when: turning a scene into a set of layers that can move on their own.

## 1. Look at the scene

Decide what must move, swap, recolour or reveal what lies behind it; keep the rest as ground. Check crossings (a pole passing front and back may need two pieces). Leave baked-in glass, smoke and light in place if moving them exposes the old ground.

Limits: whole scenes take several rounds and remain unreliable on busy pictures. Thin parts (whiskers, stems, letter outlines, railings, pipes) drop or pull background along; nets, lace, lattices and see-through things are not separated; nested things tear apart. Doors and gates work, lattice sails do not; garments piece by piece often have fringe, hand-hole or buttonhole faults.

## 2. Name the things

Use [layerfind](../../tools/artpipe/capabilities/layerfind/README.md). In `elements`, give each thing a name and short `say` phrase, plus `place` or `at` box when two things look alike. Set `only: true` once every movable thing is named.

Example — move the left blue cooking pot and right orange pitcher, keeping the rest fixed:

```sh
./art plan '{"steps":[{"id":"find","kind":"layerfind","engine":"sam3",
  "input":"eval/artpipe/shipset/store/scenes/flat_vector_kitchen.image.webp","only":true,"seed":17,
  "elements":[{"name":"pot","say":"blue cooking pot","at":[35,440,205,610]},
              {"name":"jug","say":"orange pitcher","place":"right"}]}]}' --save kitchen-find
./art run kitchen-find
```

Inspect `preview.png` and `questions/` (or `warnings` and `order` in `find.json`) for missing or merged items and front/back order before lifting.

## 3. Lift in rounds

A round lifts the front items and draws what they hid; a bad drawing spoils later rounds, so set `review_rounds: true` to review each stop. **Start** with [layerise](../../tools/artpipe/capabilities/layerise/README.md) using the finder's names, or pass `tree` pointing to its `tree.json` instead of `elements` and `only`:

```sh
./art plan '{"steps":[{"id":"scene","kind":"layerise","input":"eval/artpipe/shipset/store/scenes/flat_vector_kitchen.image.webp",
  "only":true,"review_rounds":true,"formats":[],"seed":17,
  "elements":[{"name":"pot","say":"blue cooking pot","at":[35,440,205,610]},
              {"name":"jug","say":"orange pitcher","place":"right"}]}]}' --save kitchen-1
./art run kitchen-1 --detach
```

The first line of `./art status` and `report.json` says how far it is (here `round 1 of 1 waits for your picks: small_things_1 (pot, jug)`, as small items leave together) and names remaining stops.

**Look** at `review_round.sheet` (larger views in `sheets`). Each row shows one item and candidate drawings without it; `*` marks the proposal and `!` a doubt. Choose a draft where only that item left cleanly (here `whole_1`, as the proposal loses the green jar).

**Answer** in `steps/answer.json` (the next step pre-filled with proposals) — change only what is wrong:

| You see | Write |
|---|---|
| A better drawing | `"take":"whole_1"` |
| No good drawing | `"again":[{"round":1,"thing":"small_things_1","say":"the bare worktop goes on"}]` |
| Blue shade S1, loose piece 4 | `"whose":{"S1":"ground","4":"jug"}` |
| Wrong thing in front | `"changes":[{"front":["jug","pot"]}]` |
| Something not found or new | `"elements":[{"name":"cup","say":"white cup","at":[60,80,120,150]}]` |

`questions` lists the key doubts with answers to copy. Limits: the proposal is often not best, a wrong outline appears only at the first stop, and items over a person (even bubbles) can block lifting that person.

**Send** as `review_round.send` directs:

```sh
./art plan RUN_FOLDER/scene/steps/answer.json --save kitchen-2
./art run kitchen-2 --detach
```

Answers hold until changed; repeat until the first line says `finished`. If `lifted` or `moved` shows a fault, send `answer.back` to redo a round. To lift more from a finished set, run an [edit removal](kinds/edit.md) and lift with that `layerset`. Full reference: [layerise](../../tools/artpipe/capabilities/layerise/README.md).

### Clothing and things worn or held

Name a held thing separately if it should move by itself. In rounds, `carried_by` names what carries it. For clothing, name what is visible beneath an outer piece with `over` on that element. Stop at what the picture shows beneath, or at the innermost clothes.

To lift a single garment, start with [edit removal](kinds/edit.md) and `outline_only: true`. Use a short `element` such as “ochre shoulder bag” and list straps and buckles separately. Check `outline-preview.png` at 200%. Add straps and buckles by number in `goes_too`, or by box if an outline is missing. A collar or lapel that cannot come off leaves a notch.

Run the removal with `outlines_from`, numbered `remove_target`, `edit_model: "klein-4b"` (when the picture has no recorded model), and `stays` for covers. Choose a draft, then in `layerise` pass the original as `input`, the chosen source-base draft as `behind`, its `-removed.png` as `mask`, and `layer`. In `over`, give numbers from that sheet or words for missed outlines. Klein draws hidden cloth by default; set `edit_model: "flux3-klein"` for FLUX.3 under the conditional FLUX Kommunity License. Source supplies visible cloth.

If a piece is wrong, answer `questions/pieces.png` with `pieces`, the sheet sign and `take` or `drop`. On `steps/choice/cover-places.png`, compare each cover at 200%. Use `picks` with `round: 1`, the layer name as `thing`, and an answer for every place, such as `"places":{"P1":"alone_2","P2":"seen"}`. A single `take` applies to all places. Use `seen` for the source or try another draft if the neighboring cloth moved. A draft marked “No outline found” needs an explicit pick. Paint goes under the narrow rim where the cover meets the seen garment. Opaque seen cloth stays as it was. Lift the next piece from the new background and pass the previous `layerset`. Check each garment alone on bright and dark ground and shifted by 12% at 200%, especially where a cover lay.

## 4. People and joints

After a person leaves, `layerise` splits head, trunk and limbs while keeping the resting picture exact. Inspect `people/NAME_parts.png`, `people/NAME_drawings.png` (hidden paint) and `people/NAME_turned.png` at 200%.

Heads turn best. Beneath legs and arms over the trunk, hidden paint often fails (extra legs, second sleeves, scraps); pick another draft or answer `"stay"`. Crossed arms are not handled. Held things follow the hand (limited testing).

Name an animal's parts in `parts`, not `elements`: `{"cat": {"made_of": "short grey fur", "head": {"say": "head with ears", "joint": {"at": [x, y], "kind": "turn", "range": [-15, 15]}}}}`. Animals work only partly (head/tail better than legs); robots and toys are untried.

To change a split, `resume` the last round with `parts`:
- `"whole"` keeps one layer; `"stay"` keeps a part on its carrier; `{"with": NAME}` joins parts;
- `{"joint": [x, y]}` moves a joint; `{"front": "part" | "rest"}` sets overlap order;
- `{"take": 2, "sheet": SIGN}` picks a drawing (`seed` or `behind` draws anew; with `made_of`, `behind` is sent as written);
- `{"whole": {"take": 2, "sheet": SIGN}}` picks another held-item draft without the hand.

For hidden surfaces behind one moving joint (or a divided limb cap or opening interior), see [joint under-painting](JOINT-UNDER.md).

Know the [limits](../../tools/artpipe/capabilities/layerise/README.md#limits-of-people-in-parts) first.

## 5. Give moving things their parts

Name each moving part in `elements` with `part_of`, `joint` and optional `behind` (empty ground). It leaves before its carrier so hidden paint completes; name a projecting part with `part_of` so it lifts first.

- `kind`: `turn`/`swing` about `at`, `hinge`, `slide` towards `to`, `scale_from` along `line` (two points), or `rope` (`at`, `to`, `tied`). `0` is rest; degrees run clockwise; positive hinge angles bring the free edge nearer.
- `plane`: four rectangle corners in order (first two on the hinge line, or square round a wheel rim).
- `front`: `"part"` over carrier (wheel); `"rest"` under carrier (door leaf, boom) and extended for motion.
- `tied`: `{"to": "boom", "values": [[-15, 15], [0, 0], [15, -15]]}` syncs a follower without its own `seconds`.

Inspect `moving/NAME_turned.png` at 200%. Fix a wrong joint or `part_of` by resuming the last round with only `name`, `part_of` and `joint` (no redraw). Full motion fields: [layerise](../../tools/artpipe/capabilities/layerise/README.md#parts-of-things-that-move) and [livesplash](../../tools/artpipe/capabilities/livesplash/README.md#part-trees).

## 6. Check, refine and split further

Compare the rest composite with the source. Inspect each layer on a colour absent from the picture, move it through its range, and check for gaps, doubled outlines, scraps or leftover shadows. `made` masks show filled paint; read `open` in the report, then inspect the pictures yourself. Hide `NAME_rim_rest` when `NAME` moves (if a real part landed there, add it to `NAME`'s outline or `elements`).

- Blocked openings: inspect `openings/` and run [layerwork](../../tools/artpipe/capabilities/layerwork/README.md) with `do: "gaps"` before filling hidden paint.
- Line art, lighting and 3D turns: split ink from flat colour with [line_split](../../tools/artpipe/capabilities/line_split/README.md), split light/shading with [light_split](../../tools/artpipe/capabilities/light_split/README.md), or turn a flat-lit figure slightly with [TURN3D.md](TURN3D.md).
- Motion preview: use [livesplash](../../tools/artpipe/capabilities/livesplash/README.md) or [cutoutrig](../../tools/artpipe/capabilities/cutoutrig/README.md).

## 7. Export

The PNG stack is always written (`formats: []` in `layerise` writes only that stack). Pass the final round's `@RUN:scene` as `layerset` to [layerexport](../../tools/artpipe/capabilities/layerexport/README.md) with `formats: ["psd"]` (or `ora`, `parts`, `spine`, `dragonbones`). Keep `tree.json` beside the export if parts move, and hide `At rest (hide when moving)` during motion. For direct OpenRaster pack/unpack with GIMP or Krita, see [layers](kinds/layers.md).
