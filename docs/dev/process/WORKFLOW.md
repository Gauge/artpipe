---
audience: dev
covers: [eval/artpipe/blocks/, tools/dev/nvme-sync, tools/dev/nvme-art]
verified: 4f35f1ff4
---
# Build, validate, review and report
Read when: you build or change a feature, run its validation, or finish a task.

## Building blocks
- One block at a time. Per block, in order: build the feature; write the smallest validation that proves it works; run it over a corpus; move on only once confidence is high, having covered the edge cases, styles and model variants worth testing.
- A block counts as finished only after a reviewer has looked at its result on a subject it has never seen. <!-- policy -->
  Its guide records the observed limits and review coverage. The report names the subject, who looked and what they saw.
- Follow [design/OPERATIONS.md](../design/OPERATIONS.md) for the block definition and reliability rules, unless measurement shows a better way. Then say so in the report.
- Default pass rules: AI blocks pass at least 70% on a single seed, 95% within 4 seeds, and no group below 75%. CPU blocks are exact, with every measured error within its stated limit. Checks catch at least 90% of planted defects and fail at most 10% of clean cases. <!-- policy -->
  `eval/artpipe/blocks/harness.py` reads them from a suite's `RULE`; a group under the floor on its first seed only is reported as a fact, and an exact suite fails on any clean case a check flags.
- Test sets mix generated-then-frozen images and licensed collected images.
  Character tools get bug fixes only. <!-- policy -->
  Old CLI kinds stay as thin pointers: `./art describe ALIAS` reports `alias_for` its parent kind.
- A picture from words has no default model for a caller: `tools/artpipe/choice.py` answers with the ways and the ranges of liked pictures. `default_engine` in `tools/artpipe/model_profiles.py` serves internal steps and kinds that edit, fill or repair: it returns the first engine of the kind's family list, or `sdxl` when a draw step names an SDXL setting. A promoted tuned profile adds sampling hyperparameters (`TUNED_OVERLAY_FIELDS`) for that exact model. Change defaults only when a tested setting wins on measurement.
- The edit bench measures engines whose weights are non-commercial too, and its `report.py --compose` picks each style's default only among the engines not named in `NON_COMMERCIAL`.
- Replacing an existing implementation: migrate its callers and prove identical output (pixels or ComfyUI graphs), or a measured improvement, before removing the old code.

## Variables
Before testing, list every variable that affects the block: input properties, parameters, engines, sizes, alpha, colour spaces and edge cases. Justify each test variation by the failure it targets. The report carries a variable-coverage table.

## Bench harness
Case sets, `local_only`, the shipset, `PARALLEL`, item `retry`, `role` and `skip`, and advisory checks are described once in [BENCH.md](BENCH.md).

## Speed
- The bench groups items by engine and runs each engine's items together, so a suite loads each model once per run; a rerun reuses cached results unless `--fresh`. See [BENCH.md](BENCH.md).
- Unit tests stay tiny; the suite stays at or under 5 minutes. <!-- policy -->
  The block bench is a separate command from the test suite.
- Hold the GPU lock for at most about 10 minutes at a time and do CPU work while you wait (`./art doctor` warns past 10 minutes). Share one GPU: queue at `--priority 1`. <!-- policy -->

## Checks and review
- Every check measures the final output (rendered pixels, skinned vertices, written files), not the option you set. Show each check failing on a known-bad case before you trust its pass. Never loosen a check or reuse images to pass a result. <!-- policy -->
- Automated runs rely on measured checks rather than manual image inspection. <!-- policy -->
Use the reviewer model where no known answer exists. See [vision review](../map/vision-review.md) for the client and configuration.
- The reviewer policy, word for word from [DECISIONS.md](../../artpipe/DECISIONS.md): "Measure first; rank gate passes by their measured checks and review the best until the first accept (at most 3 per slot); never review a gate fail or repeat an identical request (the review log answers it)." <!-- policy -->
  `reviewrank` is that helper: it ranks gate passes, never reviews a gate fail, and stops at the first accept or after `max_reviews` ([map/vision-review.md](../map/vision-review.md)).
- Parts first: outputs carry named, separable parts (mesh parts, material IDs, layers, masks, clips) so one part can change while the rest stays byte-identical where possible. Use standard files (glTF/GLB, VRM 1.0, PNG, EXR, KTX2). Keep options plain with neutral defaults. No engine projects or in-engine tests.
- Original subjects only: no existing characters, franchises or named artists' styles. Flag non-commercial or research-only licences and ask before adopting them. <!-- policy -->
- Quality claims need numbers on a fixed, varied test set compared with the current default. Report failures plainly.

## Reporting
- Write the report to `output/blocks/<block>/REPORT.md` (other work: `output/<task>/REPORT.md`). It holds the variable-coverage table, per-group pass rates, worst cases, bench runtime and a decision. Also list what each option does in one line, the commits, validation paths, what you deferred and gaps that block use.
- The edit block's `eval/artpipe/blocks/edit/report.py` prints Markdown tables from the finished bench runs it is given: one row per run with its single-seed and within-seed rates and decision, then per engine the style, subject and variable rates, the checks that failed on first-seed rows, the median render time per job and the first run's check validation. `--aligned` adds the advisory aligned-review readings.
