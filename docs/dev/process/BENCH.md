---
audience: dev
covers: [eval/artpipe/blocks/harness.py, eval/artpipe/shipset/, tools/dev/dev_main.py]
verified: 4f35f1ff4
---
# Block benchmarks
Read when: adding or running a measurement suite.

From the worktree root, use `tools/dev/art-dev bench` to list suites. Use `tools/dev/art-dev bench BLOCK --list` to see the selected items before running them. The [harness guide](../../../eval/artpipe/blocks/README.md) describes filters, check fields and scoring.

A suite can use a local validation set under the runtime home or the [frozen shipset](../../../eval/artpipe/shipset/README.md). Keep rights and provenance with each input. Use a varied set of styles and subjects, known clean controls and deliberate defects with named target checks. Compare engines or settings on the same inputs.

Model checks need both single-seed and within-seeds results. Exact checks use the fixture as the answer. State which fields you changed and why. Report per-group misses separately from an aggregate pass.

Results and cache files live in the selected output directory. Use `--fresh` when you need to rerun successful items. Keep the summary and worst output cases for review. Do not claim a bench passed on the basis of a small subset.
