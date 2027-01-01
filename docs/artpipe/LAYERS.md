---
audience: caller
covers: [tools/artpipe/layer_steps.py, tools/artpipe/layer_rounds.py, tools/artpipe/layer_stops.py, tools/artpipe/layer_answers.py, tools/artpipe/layer_added.py, tools/artpipe/layer_garment.py, tools/artpipe/layer_cover_choices.py, tools/artpipe/layer_held.py, tools/artpipe/layer_people.py, tools/artpipe/layer_things.py, tools/artpipe/part_make.py, tools/artpipe/layer_receiver.py, tools/artpipe/layer_motion.py, tools/artpipe/capabilities/layerise/, tools/artpipe/capabilities/layerfind/, tools/artpipe/capabilities/layerwork/, tools/artpipe/capabilities/layerexport/]
verified: 96a19ab96
---
# Taking a picture apart into layers
Read when: separating a still into parts that can move on their own.

## 1. Look at the scene

Choose what must move and what can stay in the background. A crossing may need front and back pieces. Whole scenes take several rounds and are unreliable on busy pictures. Nets, lace, lattices and see-through things are not separated. Check thin outlines, transparency and nested objects by hand. Leave glass or light in place if moving it exposes the original background.

## 2. Name the things

Run [layerfind](../../tools/artpipe/capabilities/layerfind/README.md) to preview which outlines match your names. `./art describe layerfind` gives the preview plan. Give short phrases in `elements`. Distinguish similar items with `at: [x0,y0,x1,y1]` in source pixels or `place` (`left`, `right`, `top`, `bottom`, `front`, `middle` or `centre`). Check `preview.png`, `find.json` and `questions/` for misses and wrong foreground order. A small item in front of a person can block lifting the person. Check the first outlines and any later outline-review stop before choosing drafts.

## 3. Lift in rounds

A round lifts foreground pieces and generates the paint they covered. Errors can carry into later rounds. Set `review_rounds: true` to inspect each stop. To reuse the finder's outlines on `layerise`, supply its `tree.json` as `tree` and set `only` on the finder. In the example without a tree, `only: true` searches just the named items and `formats: []` writes the PNG layer stack without additional exports. Replace the image path and phrases.

```sh
./art describe layerise --full
./art plan '{"steps":[{"id":"scene","kind":"layerise","input":"input/still.png","only":true,"review_rounds":true,"formats":[],"seed":17,"elements":[{"name":"pot","say":"blue cooking pot","place":"left"},{"name":"jug","say":"orange pitcher","place":"right"}]}]}' --save layer-start
./art install --dry-run --job layer-start
```

The installation preview lists downloads without fetching them. After `./art doctor --job layer-start` confirms the job can run, use `./art run layer-start --detach`. Use the run's manifest path in `./art status MANIFEST`. Its `stands` field, when present, summarizes the layer work. Read `state` in the layer step's `report.json` for the current stop, missing drafts or a finished stack with gaps.

At a review stop, read `review_round` in `report.json`. The generated `steps/answer.json` is relative to the layer step's output folder. Keep the job’s `steps` array and edit the step inside it.

Check every opening for unwanted additions such as a hand and for hidden outlines that fail to close. If you see either defect, redraw the opening with another seed before accepting it.

- **Pick drafts.** Look at `sheet` or the larger `sheets`. `*` marks the proposed draft and `!` flags a doubt. Set `take` on the item's `picks` row. Keep `round`, `thing` and `sheet`, the identifier for that sheet. For a blue shade mark or a numbered loose piece, set `whose` beside `picks` in the step, for example `"whose": {"S1":"ground","4":"jug"}`. Keep a `picks` row for the shade's item in that round. Read `questions` and `more_questions` in `report.json` for the mark and its suggested answer.
- **Correct outlines and order.** Use `elements` for a missed item or `changes` with `{"front":["jug","pot"]}` to place the jug in front of the pot. If a stop offers a `give_to` answer and an outline or order change, send the piece placement in its own step and check the next stop before sending `elements` or `changes`.
- **Recover a poor draft or a finished round.** On a draft stop, use `review_round.answer.again` and describe the exposed area in `again[].say` or change its seed. At a completed-round stop, inspect `picture` and `leftovers`. If `lifted` or `moved` shows a fault and `review_round.answer.back` is present, keep `id`, `kind`, `input` and `review_rounds` in the step and replace its other fields with that back answer. To change a finished round manually, set `resume` to the preceding `steps/rounds/NN.json` checkpoint from the same source, such as `02.json` for round 3.
- **Continue.** Copy the answer file's full path from `review_round.send` into `./art plan ANSWER_JSON --save NEXT_JOB`. Replace `NEXT_JOB` with a fresh name and use `./art run NEXT_JOB --detach` after the readiness check. Use `review_round.to_come` for remaining stops. Check for gaps even when the state begins with `finished`.

### Clothing and things worn or held

Name a carried item you want as a separate part and set `carried_by` to what carries it. In rounds, put `over` on the outer garment's `elements` row and name the visible garment beneath it. Without that relationship the outer garment can stay attached. Stop where the source shows the innermost garment.

For a single garment, use [outline and removal](REMOVALS.md). Set the original as `input`, the source-base removal draft as `behind`, its `-removed.png` mask as `mask`, and the garment name as `layer` on the step. The source-base draft keeps the nearby source pixels. Here the step's `over` is a list of covers to remove, using numbers from the removal sheet or words for missed covers. Read `steps/choice/cover-places.png` and use `picks[].places` to choose per cover. A draft marked `No outline found` requires an explicit choice to use it. To lift another garment, start from the resulting background and pass the preceding `layerset`. Examine each garment alone and shifted. Look for notches at collars and lapels, ragged fringes and holes around hands or buttons.

## 4. People and joints

Inspect `people/NAME_parts.png`, `people/NAME_drawings.png` and `people/NAME_turned.png` when present. In a resumed step, use `parts` to adjust a person or name an animal's parts. Heads turn best. Paint hidden behind arms and legs often fails, crossed arms are not handled and animals work only partly. Use `stay` if the paint behind a joint fails. When `made_of` is set, the ordinary part draft uses `behind` as written. To recover a held item behind a hand, the request incorporates `behind` into the larger instruction. See `parts` in `./art describe layerise --full` and [painting behind a joint](JOINT-UNDER.md) for difficult covers.

## 5. Give moving things their parts

In `elements`, set `part_of` to the parent and define `joint`. Choose `turn` or `swing` about `at`, `hinge` about the first edge of `plane`, `slide` towards `to`, `bend` along `line` from the root to the tip (hair or cloth), `scale_from` across a two-point `line`, or `rope` with `at` and `to`. `range` measures from zero at rest. `front: "rest"` tucks the part beneath its carrier, and `tied` makes it follow another part. Say what the part covers in `behind`. Give every joint in the first request, since a part added midway comes without one. Inspect `moving/NAME_turned.png` at both ends of travel. To fix only its motion, resume the last round with just `name`, `part_of` and `joint` on the affected `elements` rows.

## 6. Check, refine and split further

Compare the resting composite with the source. Move each part over a contrasting background. Check for gaps, doubled outlines and stranded shadows. Inspect `open` in `report.json` for areas that need more paint. Hide each `NAME_rim_rest` layer when its part moves. If a real piece landed there, include it in the part's outline or name it in `elements`. For a blocked opening, inspect `openings/` and run [layerwork](../../tools/artpipe/capabilities/layerwork/README.md) with `do: "gaps"`.

## 7. Export

Use `./art status MANIFEST --outputs` to find the final step's layer set. Open the set's PNG images for review. For a Photoshop file, plan [layerexport](../../tools/artpipe/capabilities/layerexport/README.md) with `layerset` pointing to its `layerset.json` and `formats: ["psd"]`. Keep `tree.json` beside the export to carry joint information. Hide `At rest (hide when moving)` during motion.
