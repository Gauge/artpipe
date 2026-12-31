---
audience: caller
covers: [tools/artpipe/item_draw.py, tools/artpipe/item_finish.py, tools/artpipe/item_finish_free.py, tools/artpipe/item_flat.py, tools/artpipe/item_open.py, tools/artpipe/item_card_fit.py, tools/artpipe/item_band.py, tools/artpipe/item_plate.py, tools/artpipe/beard_wrap.py, tools/artpipe/beard_proof.py, workflows/artpipe/six/6-shapes.json]
verified: 4f35f1ff
---
# Shapes of the objects in the six steps
Read when: preparing per-layer drawings, raw 3D shapes or rigid finishes for step 6 of a character folder

Part of [one character in six steps](SIX-STEPS.md). Once a layer's pictures lie in `2-layers/ID/`, `./art character ROOT` builds its raw 3D shape with `workflows/artpipe/six/6-shapes.json` into `6-objects/ID/_shape/` (`surface.glb`, `color.glb`, `shape.json`). A shape folder holding your own files is left alone.

For special cases:
- Angled flat attachment with sheet marks: `python tools/artpipe/item_flat.py ROOT ID OUT --seed N --run`
- Open shoe or cuff from four upright drawings: `python tools/artpipe/item_open.py SURFACE STRAIGHT OUT` (use a fresh output directory)
- Belts and crossed straps: [bands from registered drawings](BANDS.md)

## Rigid finishes in step 6

After collecting a rigid object or limb from the queue or building a thin plate, `./art character ROOT` saves its raw input under `6-objects/ID/_shape/_raw/` and finishes the working copy. Repeat this finish pass for all stored shapes without starting GPU jobs via `./art character ROOT --finish-shapes`.

The finish reads upright cards in `_straight`, enlarged cards in `_large` or isolated object drawings, keeping axis corrections within 4% per axis; read `finish` in `shape.json` and review differences above 3%. If a transverse shadow agrees across opposite cards, separate plate jobs supply `upper.glb` and `lower.glb`.

Footwear turns are fitted jointly to both outlines in every drawn view. Check `rigid_checks` for per-view error (12 mm max, higher only where drawings contradict each other), side, turn and neighbour clearance (2 mm max). For grounded pairs, only visible foreground boundaries count; `body_in_shoe_mm` goes to body review separately and never refuses a shoe. Missing sheet cutouts leave placement unjudged.

For the card fit check alone (without editing inputs), run `python tools/artpipe/item_card_fit.py PLAN.json` where `PLAN.json` sets `cards` (a directory with `000`, `090`, `180`, `270` PNGs) and `raw` (holding `color.glb`). For an interrupted mesh run, repeat `./art character ROOT` to resume collection; check `./art status RUN` if retries stop.

## Drawing inputs

Each layer keeps placed pictures `object_000.png`, `090`, `180`, `270` in `2-layers/ID/`; `close` hair has none and `beard` has no `180`. The row's `form` sets what else is needed and whether a 3D shape job runs:

| `form` | For | Also needed in `2-layers/ID/` | Shape from drawings |
| --- | --- | --- | --- |
| `object` (default) | shirt, trousers, tunic, mantle, collar, pouch, pendant | `_large/000.png`, `090`, `180`, `270` when under 600 px on the figure | yes, except cloth wraps |
| `limb` | boots, bracers, cuffs | `_straight/000.png`, `090`, `180`, `270` and `_straight/placement.json` | yes |
| `close`, hair | short beard, stubble, brows, shaved sides | `outline_000.png`, `090`, `270` (832×1216), `sample.png` | no, built from body |
| `close`, other | gloves and skin-tight layers | `back.png`, `palm.png`, `outline_back.png`, `outline_palm.png`, `sample.png` | no, built from body |
| `beard` (kind `hair`) | full beard with volume | no `object_180.png`; `outline_000.png`, `090`, `270`, `sample.png`, `_large/000.png`, `090`, `270` | no, built on face |
| `band` | belts, straps | `strip.png`, `fitting_000.png`, `fitting_090.png`, `line.json` | no, laid round figure |
| `hair` | head hair | `outline_000.png`, `090`, `180`, `270` (832×1216), `cap.png`, `lock.png`, `line.json` | no, built on head |

Cloth of `form: object` is a wrap (grown from the body, no shape job) unless its name indicates free-hanging cloth (mantle, yoke, cape, cloak, poncho, collar), it carries `with`, or `"hangs": true`. `"hangs": false` forces a wrap.

All pictures except `sample.png` need transparency. `strip.png` is flat and level (height = strip width). `line.json` gives centre lines per view in 832×1216 pixels (empty where hidden) and can excuse an unseen side with `"hidden": {"180": "the cape covers it"}`; a 3D shape still needs `000` and `090`. For bands, `fitting` sets buckle size and front position (`"fitting": false` means none):

```json
{"strip_width_mm": 45, "fitting": {"at": [[414, 556]], "width_mm": 80, "height_mm": 52, "depth_mm": 5},
 "views": {"000": [[351, 548], [414, 556], [480, 549]], "090": [[390, 551], [452, 548]], "180": [[355, 549], [478, 550]], "270": []}}
```

For `hair`, `line.json` gives `combing` (`tie` or `part` with per-view `part` lines) and `locks` (`[column, row, width]` root-to-tip per view, `null` where hidden; each lock needs front/back plus one side; empty `locks` is a bare cap):

```json
{"combing": "tie", "locks": {"ponytail": {"views": {"090": [[455, 70, 22], [470, 120, 18], [474, 175, 6]], "180": [[414, 72, 24], null, [415, 176, 7]]}}}}
```

Row options:
- `"with": "belt"` — comes off with another layer (no `without_A.png`).
- `_straight/` — upright piece turned 0/90/180/270° with `placement.json` (`openings`, `wall_mm`, `placed_rects_xywh`, `turn_back_clockwise_deg`).
- `"pair": true` — boots, gloves or bracers (left side built).
- `"views": "two"` (front/back only) or `"views": "flat"` (front in `_large/000.png`). A thin `hard` piece (side under one-fifth of front width) is built directly as a bevelled plate without a GPU job.
- `"symmetric": true` — allows a mirrored back; otherwise mirrored backs are refused. Views are also refused if too plain, mismatched in colour/contrast or height (>8%), scaled over 1.5×, or asymmetric on a straight limb.

## Generating a layer after peel

For crossings where a lock, cord or trim passes in front of and behind another object, read [local depth](LOCAL-DEPTH.md).

```sh
python tools/artpipe/item_draw.py ROOT ID [--peel-root RELEASE]
python tools/artpipe/item_draw.py ROOT ID --paint-to OUTPUT [--collar-shadow]
```

`--peel-root RELEASE` stages registered views and masks from a released peel into a fresh working root without importing drawings. `--paint-to OUTPUT` prepares four approved isolated drawings for paint (`paint.json` records roughness and nonmetallic factor for ceramic, enamel and glass); `--collar-shadow` softens broad collar shadow in profiles only. Set `PEEL_THROUGH` when peel uses a queue wrapper. Each layer's `_work/` stores jobs, results and selected rounds for restart.

How `item_draw.py` builds views:
- **Sheet reuse vs redraw:** Uses the dressed sheet directly when ≥90% area and ≥60% outline are visible with no covered patch >5% (painting only tiny gaps). At ≥80% visible with one compact obstruction (hand, pouch), tries a local cloth edit (12 px margin). Otherwise draws a complete view. Place a reviewed whole drawing at `2-layers/ID/own_VIEW.png` to reuse it, or alternatives under `2-layers/ID/_takes/VIEW/`.
- **Registration and tone:** Front leads, then back and profiles (with front as second reference). Visible features are checked to 6 px tolerance; failed candidates stay in `_work/registration-refused/VIEW.png` and the piece's own crop is continued. Registered cloth shares one median Lab tone across views, aligns to the wrap mask (excluding labelled bare skin; regenerates if scale shifts >15%), and reports side/height errors (4 px / 6 px), tone shift (4 L*, 3 a*, 3 b*), `shared_edges` and `before_fit` in `isolation.json`. Ordinary garments allow 3% horizontal edge drift. Failed views are [mended](LOCAL-DEPTH.md#a-fault-is-mended) and delivered with open faults; after up to four rounds, the best set is kept and remaining faults stand in `open`. An empty or missing front stops the run.
- **Unseen and duplicate labels:** Crops below 40 px or 3% of the largest view stay placement evidence only unless nothing else is visible. Duplicate masks without separating colour evidence keep the earliest peel layer as owner and mark both with `unresolved_labels` and `identity_status: "unresolved"`. Attached items need their own mask before the parent comes off in `labels/VIEW/ID.png`. Unseen views are generated and named in `isolation.json`; replace a wrong one in `_large/VIEW.png` or `_straight/VIEW.png`.
- **Bands, close layers and hair:** For `band`, `strip.png` comes from the plain strap interior; `fitting_000.png` is measured directly from the dressed front (using `buckle`, `ring`, `fitting` or `<id>_buckle` labels) and `fitting_090.png` estimates rim thickness (check against the sheet). `close` samples surface colour and beard or glove outlines; `hair` prepares placed views. `layer_marks` then measures band paths, cap, locks and combing. Inspect opposite profiles together.
- **Beards (`form: beard`, `kind: hair`):** Draws front and both profiles only (`outline_VIEW.png` matches `object_VIEW.png` alpha; enlarged `_large` views share one scale). After step 5 (`5-rig`), run `python tools/artpipe/beard_wrap.py ROOT [ID]` (default `beard`) to build bound `object.glb`, `palette.json`, `expressions.png` and `expressions.json` (signed clearance in mm and lip coverage) under `6-objects/ID/`.
