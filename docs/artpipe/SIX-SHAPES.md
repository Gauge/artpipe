---
audience: caller
covers: [tools/artpipe/item_draw.py, tools/artpipe/item_finish.py, tools/artpipe/item_finish_free.py, tools/artpipe/item_flat.py, tools/artpipe/item_open.py, tools/artpipe/item_card_fit.py, tools/artpipe/item_band.py, tools/artpipe/item_plate.py, tools/artpipe/beard_wrap.py, tools/artpipe/beard_proof.py, workflows/artpipe/six/6-shapes.json]
verified: 849f31f9f
---
# Shapes of the objects in the six steps
Read when: preparing per-layer drawings, raw 3D shapes or rigid finishes for step 6 of a character folder.

Part of [one character in six steps](SIX-STEPS.md). Once `2-layers/ID/` holds a layer's pictures, `./art character ROOT` builds `6-objects/ID/_shape/` (`surface.glb`, `color.glb`, `shape.json`) via `workflows/artpipe/six/6-shapes.json` (existing user-supplied shape folders are left untouched).

Special builders: angled flat attachment `python tools/artpipe/item_flat.py ROOT ID OUT --seed N --run`; open shoe/cuff `python tools/artpipe/item_open.py SURFACE STRAIGHT OUT` (use a fresh output directory); belts/straps [BANDS.md](BANDS.md).

## Rigid finishes in step 6

Raw queue outputs save under `6-objects/ID/_shape/_raw/` and finish into the working copy. Re-run finishes on stored shapes without GPU jobs via `./art character ROOT --finish-shapes`. Finishing keeps axis scaling within 4% per axis (review `finish` in `shape.json` above 3%); opposing transverse shadows split into `upper.glb` and `lower.glb`.

Footwear fits both outlines jointly across views; check `rigid_checks` (per-view ≤ 12 mm, neighbour clearance ≤ 2 mm; `body_in_shoe_mm` goes to body review and never refuses a shoe). Run `python tools/artpipe/item_card_fit.py PLAN.json` (`cards`, `raw`) for a read-only card check. Repeat `./art character ROOT` to resume interrupted mesh collection.

## Drawing inputs (`2-layers/ID/`)

Each layer stores transparent `object_000/090/180/270.png` (`close` hair has none; `beard` omits `180`). `form` sets extra inputs and whether a 3D shape job runs:

| `form` | Extra files needed | 3D shape job |
|---|---|---|
| `object` (default) | `_large/000..270.png` when under 600 px | Yes, unless cloth wrap (`hangs: false`; free-hanging names or `hangs: true` / `with` run a shape) |
| `limb` (boots, bracers) | `_straight/000..270.png` + `placement.json` (`openings`, `wall_mm`, `placed_rects_xywh`, `turn_back_clockwise_deg`) | Yes |
| `close` (hair / other) | Hair: `outline_000/090/270.png` + `sample.png`; other: `back/palm.png`, `outline_back/palm.png`, `sample.png` | Built from body |
| `beard` (`kind: hair`) | `outline_000/090/270.png`, `sample.png`, `_large/000/090/270.png` | Built on face (`beard_wrap.py`) |
| `band` (belts, straps) | `strip.png` (level, height = width), `fitting_000/090.png`, `line.json` (`strip_width_mm`, `fitting` or `false`, `views`) | Laid round figure |
| `hair` | `outline_000..270.png`, `cap.png`, `lock.png`, `line.json` (`combing`: `tie`/`part`, `locks` `[col,row,width]` per view, `null` when hidden) | Built on head |

All pictures except `sample.png` need transparency. `line.json` uses 832×1216 coordinates (empty where hidden) and may excuse an unseen side via `"hidden": {"180": "reason"}` (3D shapes still require `000` and `090`). For `band`, `fitting` sets buckle size and front position (`"fitting": false` for none):

```json
{"strip_width_mm": 45, "fitting": {"at": [[414, 556]], "width_mm": 80, "height_mm": 52, "depth_mm": 5},
 "views": {"000": [[351, 548], [414, 556], [480, 549]], "090": [[390, 551], [452, 548]], "180": [[355, 549], [478, 550]], "270": []}}
```

For `hair`, `line.json` sets `combing` (`tie`, or `part` with per-view `part` lines) and `locks` (`{"ponytail": {"views": {"090": [[col, row, width], ...], "180": [..., null, ...]}}}` root-to-tip; each lock needs front/back plus one side; empty `locks` is a bare cap). Row flags: `"with": "belt"` (no `without_A.png`), `"pair": true` (left side built), `"views": "two"` or `"flat"` (thin `hard` pieces with side < 1/5 front width build directly as bevelled plates without GPU), `"symmetric": true` (otherwise mirrored backs are refused; views are also refused if too plain, height differs > 8%, or scaled > 1.5×).

## Generating a layer after peel

For parts passing both in front of and behind another object, see [LOCAL-DEPTH.md](LOCAL-DEPTH.md).

```sh
python tools/artpipe/item_draw.py ROOT ID [--peel-root RELEASE]
python tools/artpipe/item_draw.py ROOT ID --paint-to OUTPUT [--collar-shadow]
```

`--peel-root RELEASE` stages registered views and masks without importing isolated pictures. `--paint-to OUTPUT` prepares four approved isolated pictures for paint (`paint.json` records roughness and nonmetallic factor for ceramic, enamel and glass); `--collar-shadow` softens broad collar shadow in profiles only. Set `PEEL_THROUGH` when peel uses a queue wrapper. Each layer's `_work/` stores jobs, results and selected rounds for restart.

- **Sheet reuse vs redraw:** reuses the dressed sheet directly when ≥ 90% area and ≥ 60% outline are visible (no covered patch > 5%); tries a local cloth edit (12 px margin) at ≥ 80% visible with one compact obstruction; otherwise generates a full view. Place a reviewed override at `2-layers/ID/own_VIEW.png` or alternates in `_takes/VIEW/`.
- **Registration and mending:** front leads, then back/profiles with front as reference (6 px feature tolerance; refused candidates save in `_work/registration-refused/VIEW.png`). Registered cloth aligns to one median Lab tone (excluding bare skin; regenerates if scale shifts > 15%) and logs errors in `isolation.json`. Failed views are [mended](LOCAL-DEPTH.md#a-fault-is-mended) up to four rounds; an empty/missing front stops the run.
- **Labels, bands and beards:** crops < 40 px or < 3% of the largest view stay placement evidence only; unresolved duplicate masks stay on the earliest peel layer (`identity_status: "unresolved"`). Attached items need their own `labels/VIEW/ID.png` before the parent peels. For `form: beard`, run `python tools/artpipe/beard_wrap.py ROOT [ID]` after `5-rig` to write bound `object.glb`, `palette.json`, `expressions.png` and `expressions.json` under `6-objects/ID/`.
