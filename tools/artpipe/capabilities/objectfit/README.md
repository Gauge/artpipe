# objectfit

Fit object-only shapes inside out, bind them to the accepted body, and check pose clearance.

Results vary from one input to the next. Look at each one before you use it.

Read when: fitting staged clothing, wraps, bands, hair and rigid accessories inside out onto a rigged character (`5-rig/rig.glb`), binding weights and verifying pose clearance (`fitted.glb`, `review.png`, `fit.json`).

## Fit staged layers to a rig

Pass `inventory` (`2-layers/step.json` from a six-step character folder) and optional `shapes` (one `+Y` up, `+Z` front GLB per object-only layer in inventory order; omit `close`, `band` and long-hair layers). Set `body` when the rig has multiple skinned meshes. Use [dress_stack](../dress_stack/README.md) to orchestrate a full outfit.

```sh
./art plan '{"steps":[{"id":"fit","kind":"objectfit","inventory":"char/2-layers/step.json","clearance":3,"thickness":5,"max_influences":4,"stack":true,"required_poses":["rest","arms_up","squat","walk"]}]}' --save fit-outfit
```

- **Stack and poses:** `stack: true` seats layers on anatomical supports with a 25 mm opening margin, cuts covered faces across checked poses, and writes two scenes (dressed + full skinned pieces for undressing). `poses.json` or rig clip frames test every layer; a rest-only check never passes the pose gate (use `required_poses` to enforce the full base pose set).
- **Cloth wraps and grown panels:** `kind: "wrap"` grows fitted cloth from the rig skin (`coverage`: `upper`/`lower`; `skirt`: `front`/`back`/`both`/`none`; weights copy within 30° of cloth normal and inpaint over welded edges). `form: "grown_panel"` builds panels from the rig and calibrated marks (`coverage`: `sleeveless_trunk`/`front_panel`, `front_open`, `rear_occluders`, `binding`, `thickness_mm`).
- **Close, band, hair and rigid layers:** `form: "close"` uses approved skin marks (`fitted: false` regenerates; `hands: true` for wrist-bounded gloves). `form: "band"` reads `object.glb` and `line.json`. `form: "hair"` fits the cap (`outline_*`, `cap.png`) and authored locks (`line.json`, `lock.png`, `combing`: `tie`/`part`, `style`: `braid`/`ball`/`coil`/`loose`/`drape`, `curtain`, `hang_on_back`, `tip_rows`). Rigid fittings support `surface_mount: true`, `fit_kind: "shoulders"`, `trim`, `mirror_side`/`turn_degrees`, and `tone` (lightness diffs > 6 L\* flag review). Conflicting views continue and log `drawings_disagree` in `fit.json`.

## Review

Read fit.json before promoting fitted.glb. Inspect the review sheet and the actual proof poses at target size.

Run `./art describe objectfit --full` for fields, defaults, outputs and requirements.
