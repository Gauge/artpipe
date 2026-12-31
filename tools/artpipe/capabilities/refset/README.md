# refset

Reference images for 3D character modelling and rigging from any character reference, generated in a chosen target style.

Read when: generating orthographic turnaround views, head views, expressions, poses, items, layers and swatches for 3D character modelling. See [REFSET.md](../../../../docs/artpipe/REFSET.md) for the gated build workflow and [REFCHECK.md](../../../../docs/artpipe/REFCHECK.md) for gates and reviews.

Turning a character across views is still unreliable; inspect every view before accepting.

## Plan a reference set

Pass `input` (ideally a full-body front view) plus `style` (from `workflows/artpipe/refset/styles/`), `style_file`, or `brief` (`brief.json` from `./art brief`; see [REFERENCES.md](../../../../docs/artpipe/REFERENCES.md)). Only `klein` and `qwenedit` edit engines are supported.

```sh
# With a named style
./art plan '{"steps":[{"id":"ref","kind":"refset","input":"input/front.png","style":"anime_realistic","images":["group:body","head_front","expr_happy"],"description":"short silver hair, red scarf on the left shoulder","seed":17}]}' --save refset-core
# From a character brief
./art plan '{"steps":[{"id":"ref","kind":"refset","input":"input/front.png","brief":"output/brief/brief.json","engine":"klein","front_method":"generate","images":["body_front","head_front"],"seed":17}]}' --save refset-brief
```

- **Views and canvas:** defaults to `workflows/artpipe/refset/modelsheet.json` and `tag:core` (select subsets via `images` by name, `group:NAME` or `tag:NAME`; dependencies are added). Body, base (plain form-fitting bodysuit), layer and range-of-motion views share one canvas, ground line and centre axis; head views and expressions derive from `head_front`.
- **Front and turn methods:** `front_method` is `generate`, `arms_edit` (re-poses arms only with `hand_pass` 1024 px close-ups via `hand_engine`), or `keep` (use `standing_pose: "relaxed"` for arms-down fronts). `turn_method` is `generate` or `direct_edit` (Klein for 45/90/135/225/270/315°, Qwen-Image-Edit for 180°; pass `canon_side` so back-facing turns keep side hair length).
- **Character facts and warnings:** without `description` and `brief`, the `describe` role reads one sentence from `input` (plan shows it if `metered=false`, else runs at execution); omitting both risks drift in skin tone, age or species. Warns on large face lightness shifts (cannot catch wrong age or DWPose-missed faces such as robots).
- **Gated builds:** set `candidates` (`1..8`), feed accepted `body_front`/`head_front` back via `canon_body`/`canon_head` (automated by `eval/artpipe/refset/build.py`), and measure sets with `eval/artpipe/refset/measure.py`.

## Review

Open sheet.png at full size: every body view must stand on the ground line with the guide lines crossing the same body parts. Check each image against its purpose in refset.json, one-sided items, hands and the target style.

Run `./art describe refset --full` for fields, defaults, outputs and requirements.
