---
audience: caller
covers: [tools/artpipe/reviewlog.py, tools/artpipe/reviewrank.py, workflows/artpipe/refset/acceptance.json, eval/artpipe/refset/gate.py]
verified: 4f35f1ff
---
# Reference sets: gates and reviews
Read when: a view fails a gate, or a review waits

## Gate checks

Pixel checks cover resolution, foreground sharpness, background (border spread, single subject, flat
backdrop) and cropping. Pose checks cover body keypoint error and PCK against the requested
skeleton, hand landmark error, facing, back views showing no face, and cross-view eye, guide, ground
lines and height. Identity checks use DINOv3 against the accepted front, input and optional identity
references by view.

No local VLM runs in the gate: SAM 3 checks visible inventory items (`inventory`, one batch per gate
run), `turnangle` measures view angle (`view_angle`, torso symmetry and DWPose face landmarks), and
the yes/no visual checks (style, artifacts, finger pose, expression, bodysuit, front parts on back
views) go to the vision endpoint in `tools/artpipe/vlm_client.py` in one request per image, logged
and cached in the review log. Hand crops and the same-view reference pair keep separate requests.

Key checks (limits live in `workflows/artpipe/refset/acceptance.json`):

- `occlusion`: knee and ankle confidence must not jump against the same-view reference (keeps closed
  skirts from opening on legs; back views compared to front check only a rise).
- `cross_view` knee and hip lines: skipped when clothing hides knees (`measure.knees_hidden`: mean
  DWPose knee confidence < 0.6 or silhouette wider than 0.3 of figure height at the knee row) or
  hips (`measure.hips_hidden`: mean hip confidence < 0.6).
- `turn_lean`: on back three-quarters (with `--anchor YAW=PATH` or accepted views),
  `turnangle.neighbour_lean` checks that the view sits between the accepted back and profile.
- `palette`: share-weighted Oklab drift against the accepted front (limit 6.0; gross off-design
  guard only, does not catch small named colour drifts).
- `arm_colour`: chroma match of each arm segment against the reference; flags added sleeves or gloves.
- `hand_open`: cropped requested hands must be open with separate fingers.
- `old_arms` (with `front_method: arms_edit`): flags skin left where the input's arms were.
- `front_on_back`: checks that `front_only` inventory items do not appear on back-facing views using
  short `back_questions`. Questions prone to false positives on folds (bows, splits, pleated
  underskirts) are advisory (`gating: false`, recorded with `would_fail`) and need visual review.

## Fewer reviews: log, rank order, trust

Every review lands in `data/artpipe/reviews/log.jsonl` (`ARTPIPE_REVIEW_LOG` overrides;
`tools/artpipe/reviewlog.py`): pixel hash, question, references, prompt version, model, check
values, verdict and score. `reviewer.py`, `vlm_client.ask`/`ask_json` and `lookreview` write to it;
identical requests are served from cache. Controls and unusable answers are never cached.

```sh
./art reviews stats                                  # reviews, cache hits, controls, sources
./art reviews show IMAGE [--log PATH]                # every stored row for one image
./art reviews import labels.jsonl --source NAME      # earlier labelled reviews (idempotent)
./art reviews pick RUN/STEP/gate.json --front FRONT  # ranked review per view (--dry: ranking only)
./art reviews trust --md [--reviewer NAME]           # which checks agree with reviewer verdicts
./art reviews replay slots.json [--second-pass]      # reviews a policy would spend, changed picks
```

`show` accepts an image path or a 64-character pixel hash and returns every stored row for that
hash. `--log PATH` reads another log file.

`tools/artpipe/reviewrank.py` ranks candidates across flows (`refset` and `posekit` `gate.json`,
`brief` `check.json`, or a JSON list of `{slot, id, image, gate_ok, checks}`; in Python:
`reviewrank.review_ranked(cands, review)`). It never reviews a gate fail, ranks passes by weakest
margin to a limit (then mean margin), reviews best first and stops at the first accept or after
`max_reviews`. Policy lives in `workflows/artpipe/refset/acceptance.json` under `review`:

- `review_at: final` (default) reviews only a stage's final pick; chain steps take the best pass
  unless a check is within `near_limit` of its limit or an advisory check would fail. `every`
  reviews each step.
- `second_pass: false`: one reviewer pass. `control: run`: one fresh known-bad control per run; a
  missed control stops the run.
- `trust`: a check decides alone only when its lower 95% Wilson bound of agreement with reviewer
  verdicts reaches `min_agreement` over at least `min_samples` reviewed images from at least
  `min_groups` runs (`./art reviews trust`).

Back to [REFSET.md](REFSET.md).
