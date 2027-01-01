---
audience: caller
covers: [tools/artpipe/joint_under.py, tools/artpipe/joint_guard.py, tools/artpipe/layer_work.py]
verified: 7752c897f
---
# Painting hidden areas behind a moving joint
Read when: preparing a moving joint on a layered picture — painting behind a cover, building a divided limb cap, adding an opening interior (mouth, beak, chest, bag), or completing layers behind a moved part. For removal drafts behind an attached arm or hand, see [removal drafts](REMOVALS.md).

## What the joint uncovers

Describe what shows when the moving part and its held pieces are gone. The fill generates words and painted-hole drafts together. Set `stop_at: "drafts"` to pause after draft generation; inspect the candidates, then rerun with `emptied` (the result's `peel_state` path) and `pick` without regenerating. Without `stop_at: "drafts"`, the step picks a candidate automatically unless `pick` is set and completes the joint.

The chosen draft is searched once for the figure and its parts; background pixels outside the figure go to the scene layer. Unknown neighbouring layers stay untouched and are listed in the report so you can name them in `behind_parts`.

## Prepare one joint with `layerwork do=under`

Start from a reviewed layer set and its original picture, using names from `tree.json`. For a second joint, pass the first joint's returned `layerset.json` with the same original picture. Save the brief, run `./art plan BRIEF --brief --save JOINT`, `./art doctor --job JOINT`, then `./art run JOINT`.

```json
{"goal":"layerwork","input":"input/character.png","layerset":"output/artpipe/RUN/order/layerset.json","do":"under","layer":"forearm","along":["bowl"],"parent":"sleeve_cuff","cover":"sleeve_cuff","about":[192,760,28],"range":[-18,18],"cover_say":"indigo sleeve and rolled cuff on right arm | cuff shadow | bare forearm against pale plaster wall","behind_say":"bare right forearm and bowl | cast shadow | continuous indigo apron, waist belt, and plaster wall","shadow":"fixed","seed":17}
```

### Fields

- `layer`, `parent`, `cover`: moving part (`along` joins fragments), carrier (`parent_along` joins pieces), and front layer at the joint (`layer` or `parent`).
- `about`, `range`: pivot `[x, y]` or `[x, y, half]` in canvas pixels (positive half-width) and `[lo, hi]` turning degrees (`lo <= hi`).
- `joint_kind`: optional `"cover"` or `"divided"`; inferred from pixel overlap and geometry when omitted.
- `cover_say` (or `say`): `"thing | belongs | behind"` (or `{thing, belongs, behind}`) to remove the cover, extract the hidden limb via `cutout.dual_matte`, and clip a rounded stump across `[lo, hi]` so nothing protrudes past the cover.
- `behind_say`: describes what appears with the moving part gone; saves paired drafts and per-piece checks under `candidates/`. Add `stop_at: "drafts"` to pause for selection before lifting.
- `behind`: path to a chosen draft PNG (for example `@RUN:STEP/candidates/behind_02_tight_1.png`), used directly.
- `behind_parts`: optional `{layer_name: "thing | belongs | behind"}` for a named covered layer needing its own draft.
- `opening_say`: optional words for an opening interior behind both parts (mouth, beak, chest, bag).
- `shadow`: `"layer"` lifts the moving part's cast shadow onto a Multiply layer; `"fixed"` keeps existing cast shadows on their receivers.
- `pick`: optional map (`{"cover":"whole_1","behind":"tight_1"}`) or single candidate ID / 1-based index from `candidates/index.json`. Keep inputs and seed unchanged when comparing, or pass `emptied` from `stop_at: "drafts"` to reuse saved behind drafts.

A `divided` joint builds a cap from existing pixels on CPU when paint prompts are omitted. A `cover` joint needs `cover_say` for the hidden stump. On CPU without drafts, inspect pose sheets to see what remains missing.

### Outputs and review

Alongside `layerset.json`, `tree.json`, `composite.png`, `look.png`, `look.txt` and `work.json`, `do=under` writes:
- `alone.png` shows `layer` and `parent` separately. `alone_magenta_200.png` shows the joint crop at 200% on magenta.
- `ends.png`: both ends of `range` (`lo`, `hi`) at 1:1 native pixels on mid-grey (top) and in the picture (bottom).
- `behind.png`: empty-ground draft when present.
- `turn.png`, `turn.webp`: small 7-position overview and looping preview.
- `candidates/`: native-resolution candidates, ranked `<prefix>_sheet.png` and `candidates/index.json`.

1. Judge edges on `alone.png` and `ends.png` at 1:1 native pixels, never on `turn.png`. Neither layer may carry a sliver or outline of the other; fix cuts with `layerfind` or `layeredge` (`engine: "pixelmatte"`).
2. Inspect `candidates/` at 1:1 and `ends.png` at both travel ends. Rerun with `pick` (and `emptied` for saved behind drafts) if another candidate is cleaner. If none fits, reword `cover_say` or `behind_say` once with a new `seed`; if it still fails, report `not usable`.
3. `check_straight_cuts` and `audit` write factual notes to `work.json` only and never refuse or auto-discard a result.

### Limits

Aims for clean movement up to 15 degrees each way. Turning arms can still show creases or scraps at the shoulder; crossed arms are not handled.
