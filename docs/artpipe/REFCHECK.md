---
audience: caller
covers: [tools/artpipe/refcheck*.py, tools/artpipe/element_masks.py, eval/artpipe/refcheck/knownbad.py, tools/artpipe/reviewlog.py, tools/artpipe/reviewrank.py, workflows/artpipe/refset/acceptance.json, eval/artpipe/refset/gate.py]
verified: 849f31f9f
---
# Reference set checks, gates and reviews
Read when: a character reference set fails a check or gate, or a review waits.

## Element-by-element turnaround checks (`refcheck` via `dircheck`)

Run `refcheck` through `dircheck` with an `artpipe.char3d.inventory/1` JSON (`views` with `id`, `image`, `yaw` where 90 is character-left; `elements` with `id`, `layer`, `side`, `pair`, `pair_differs`, `canonical`, per-view `mask`, `removed`, `count`, `grade`):

```sh
./art make dircheck '{"input":"path/to/inventory.json","fix_passes":3}'
```

Omitted `masks` uses existing inventory masks, else masks with SAM 3 (`sam3.safetensors` under `python -I`; SAM License bans military, ITAR, weapons and nuclear uses). Pass `masks` (`sam3`, `vlmsam`, `grounded_sam2`, `florence2_sam2`, or `inventory`) with optional `mask_threshold` (0.5) and `mask_min_threshold` (0.15). Masks graded `wrong` or `merged` count as figure only; identical shared masks go to the element largest in other views.

| Check | Measures | Limit |
|---|---|---|
| `framing` | edge crop; crown/sole rows vs view median | 0 px edge; 0.006 height |
| `rows` | element/landmark top and bottom (one-sided if occluded) | 0.006 |
| `mirror` | back vs flipped front (whole figure / per element) | xor 0.06 / 0.0035 |
| `hull` | reprojected silhouette carving; missing/extra labels | 0.0035 / label 0.35 |
| `pairs` | left vs mirrored right (area, length, width, palette) | 0.12, 0.012, 0.25, ΔE 6 |
| `palette` | 3-colour Lab per element vs medoid view (CIEDE2000, kL=2) | ΔE 6 |
| `counts` / `faults` | connected parts; specks, bg spread, halo, banding, blur, paste seams | 0; 0 px, 0.03, 0.04, 0.05, 0.45, 0.13 |

Each pass writes `pass-N/` (`report.json`, `failing.json`, `breakdown*-layout.json` for `./art sheet`). Deterministic fixes (reframe, clear specks, recolour in mask, mirror passing pair) keep a change only when failures drop with zero new ones; remaining masked failures emit `repair/VIEW_mask.png` and prompts (proportions are never pulled toward real anatomy). Verify checks with `eval/artpipe/refcheck/knownbad.py INVENTORY OUT --case …`.

Limits: without an inventory, white clothing on white backdrop is inseparable; close crops (> 5% border) skip specks/bg/halo; hulls miss thin concavities; facial marks need their own masks.

## Gates and reviews

`refset` gate limits live in `workflows/artpipe/refset/acceptance.json`. Pixel checks cover resolution, sharpness, flat backdrop and cropping; pose checks cover body/hand landmarks, facing, no face on back views, and cross-view lines; identity uses DINOv3. SAM 3 checks visible inventory items, `turnangle` checks angle, and yes/no visual checks go to `tools/artpipe/vlm_client.py` (cached in the review log; hand crops and same-view reference pairs send separate requests).

Key gates: `occlusion` (no knee/ankle confidence jump vs reference), `cross_view` (skips knees/hips hidden by clothing), `turn_lean` (back 3/4 sits between back and profile), `palette` (Oklab drift ≤ 6.0), `arm_colour` (flags added sleeves/gloves), `hand_open` (separate fingers), `old_arms` (`arms_edit` leftover skin), and `front_on_back` (no `front_only` items on back views; fold-prone questions are advisory `gating: false`).

## Fewer reviews: log, rank order, trust

Every review logs to `data/artpipe/reviews/log.jsonl` (`ARTPIPE_REVIEW_LOG` overrides); identical requests hit cache while controls and unusable answers never cache.

```sh
./art reviews stats
./art reviews show IMAGE [--log PATH]
./art reviews import labels.jsonl --source NAME
./art reviews pick RUN/STEP/gate.json --front FRONT
./art reviews trust --md [--reviewer NAME]
./art reviews replay slots.json [--second-pass]
```

`reviewrank` (`refset`/`posekit` `gate.json`, `brief` `check.json`) never reviews gate fails, ranks passes by weakest margin to limit (then mean margin), and stops at first accept or `max_reviews`. Policy in `acceptance.json` (`review`): `review_at: "final"` (or `"every"`), `second_pass: false`, `control: "run"` (one fresh known-bad control per run; a missed control stops the run), and `trust` (a check decides alone only when its lower 95% Wilson agreement bound reaches `min_agreement` across `min_samples` and `min_groups`).

Back to [REFSET.md](REFSET.md).
