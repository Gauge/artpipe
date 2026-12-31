---
audience: caller
covers: [tools/artpipe/joint_under.py, tools/artpipe/joint_guard.py, tools/artpipe/layer_work.py]
verified: 4f35f1ff
---

# Joint Under-Painting

Read when: preparing a moving joint on a layered picture — painting what lies hidden behind a cover, building a divided limb cap, adding an opening interior (mouth, beak, chest, bag), or completing the layers behind the moved part. What an attached arm or hand covers is in [removal drafts](REMOVALS.md).

## What the joint uncovers

Describe what should show with the moving part and its held pieces gone. The fill offers words and painted-hole drafts together. With `stop_at: "drafts"` the step ends there; look, choose one, and run the same step with `emptied` (the `peel_state` in its result) and `pick`. The chosen draft is searched once for the original figure and its parts. Ground belongs to the scene where its paint continues between the parts. Unknown neighbours stay untouched and are named in the report.

The ends sheet shows both ends of the requested range at native resolution. Check the contact line, any openings and the remaining edges in the picture.

## Prepare one joint with `layerwork do=under`

Start from a checked layer set and its original picture. Supply their paths and the names in its tree. For a second joint, pass the first joint’s returned layer set with the same original picture. Save the brief, run `./art plan BRIEF --brief --save JOINT`, check `./art doctor --job JOINT`, then run `./art run JOINT`.

```json
{
  "goal": "layerwork",
  "input": "$picture",
  "layerset": "output/artpipe/RUN/order/layerset.json",
  "do": "under",
  "layer": "forearm",
  "along": ["bowl"],
  "parent": "sleeve_cuff",
  "cover": "sleeve_cuff",
  "about": [192, 760, 28],
  "range": [-18, 18],
  "cover_say": "indigo sleeve and rolled grey cuff on right arm | cuff shadow | bare adult woman forearm continuing smoothly upward against pale plaster wall",
  "behind_say": "bare right forearm and hand holding the bowl | cast shadow of forearm and bowl | the same picture without this forearm and bowl: continuous dark indigo linen apron, tied waist belt, and warm plaster studio wall outside the figure",
  "shadow": "fixed",
  "seed": 17
}
```

### Fields
- `layer`: the part that turns (exact name in `layerset` / `tree.json`; use `along` to join fragments first).
- `parent`: the carrier or covering part it hangs on or turns under (`parent_along` joins extra carrier pieces first).
- `cover`: layer name lying in front at the joint (`parent` or `layer`).
- `about`: `[x, y]` or `[x, y, half]` pivot in canvas pixels (and optional limb half-width).
- `range`: `[lo, hi]` turning range in degrees.
- `joint_kind`: optional `"cover"` or `"divided"`. When omitted, measured purely from pixels and geometry (never from English part names).
- `cover_say` (or `say`): plain words (`"thing | belongs | behind"` or `{thing, belongs, behind}`) for removing the covering part via `layer_fill_shared.fill_behind` + `draft_join.join`, outlined with `cutout.dual_matte` (`feynobg` + guided `pixelmatte`), keeping only a rounded stump up to ~1 limb width inside the cover along the limb's measured axis and clipped across `[lo, hi]` so nothing protrudes past the cover walls.
- `behind_say`: describe what appears with the moving part gone. The run saves paired drafts and per-piece checks under `candidates/` and stops for a choice.
- `behind`: give the chosen draft PNG, for example `@RUN:STEP/candidates/behind_02_tight_1.png`. The tool uses it directly.
- `behind_parts`: optional caller override dict `{layer_name: "thing | belongs | behind"}` when a single explicitly named layer needs its own separate draft instead of the one-draft lift.
- `opening_say`: optional plain words for an opening interior behind both parts (mouth, beak, chest, bag) via `layer_fill_shared.fill_behind`.
- `shadow`: `"layer"` lifts the moving part's own cast shadow onto its own Multiply layer (`layer_shadow`), or `"fixed"` keeps existing cast-shadow layers on their receivers.
- `pick`: optional map, for example `{"cover":"whole_1","behind":"tight_1"}`. Use the candidate IDs in `candidates/index.json` or 1-based positions in the list for that paint pass. A new execution prepares candidates again. Keep the same inputs and seed when comparing.

A divided joint can build a cap from existing pixels without a card when you leave out the paint prompts. A cover joint needs a cover-removed draft for the hidden stump. On CPU without those drafts, use the pose and checks to see what is still missing. A saved `behind` draft supplies what the moving part uncovers. Cover paint for the joint itself comes from `cover_say` when needed.

### What the step returns
Alongside `layerset.json`, `tree.json`, `composite.png`, `look.png`, `look.txt`, and `work.json`, `do=under` writes:
- `alone.png`: both layers (`layer` and `parent`) shown alone on mid-grey at 1:1 before turning.
- `ends.png`: both ends of the turn (the supplied `lo` and `hi`) cropped around the joint in exact 1:1 native pixels of the layer set (no downscaling), on mid-grey (top) and in the picture (bottom).
- `behind.png`: the empty-ground draft when the step had one. Read the bottom of `ends.png` to see the actual returned stack.
- `turn.png` and `turn.webp`: small 7-position overview (three positions each side of rest plus rest, on mid-grey and in the picture) and a short looping WebP.
- `candidates/`: when drafts are made, native-resolution candidate images, a ranked `<prefix>_sheet.png` and `candidates/index.json`. The sheet puts verified removals ahead of incomplete or unchecked drafts and shows each kept share.

### Reviewing & Iterating
1. Inspect `alone.png` and `ends.png` at native 1:1 pixels (never enlarge the small `turn.png` overview to judge edges): neither layer may carry a sliver, outline, or crumb of the other. If a cut needs fixing, adjust the `layerfind` words or use a second look from `layeredge` (`engine="pixelmatte"`).
2. Inspect `candidates/` at 1:1 and `ends.png` at both ends of the range. If another candidate is cleaner, re-run with `pick`. If none fits, reword `cover_say` or `behind_say` once with concrete words and a new `seed`; if it still does not fit, report `'not usable'`.
3. `check_straight_cuts` and `audit` write factual notes into `work.json` only — they never refuse or auto-discard a result.

### Limits
Works partly: aims for clean movement up to 15 degrees each way. Turning arms are the hardest part and can still show creases or scraps at the shoulder; crossed arms are not handled.
