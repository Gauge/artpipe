---
audience: dev
covers: [eval/artpipe/blocks/harness.py, eval/artpipe/shipset/, tools/dev/dev_main.py]
verified: 389757eb7
---
# Block benchmarks
Read when: adding or running a measurement suite.

From the worktree root, use `tools/dev/art-dev bench` to list suites and `tools/dev/art-dev bench BLOCK --list` to preview selected items before running. The [harness guide](../../../eval/artpipe/blocks/README.md) documents filters, check fields and scoring.

A suite can use a local validation set under the runtime home or the [shipset (frozen known-answer set)](../../../eval/artpipe/shipset/README.md). Keep rights and provenance with each input. Include varied styles and subjects, known clean controls and deliberate defects with named target checks, comparing engines or settings on the same inputs.

Model checks require both single-seed and within-seeds results; exact checks compare against the fixture. State which fields changed and why, and report per-group misses separately from aggregate pass rates.

Results and cache files live in the selected output directory. Pass `--fresh` to rerun successful items. Keep the summary and worst cases for review, and never claim a bench passed from a small subset.
