---
audience: dev
covers: [tools/artpipe/layer_fill.py, tools/artpipe/layer_fill_check.py, tools/artpipe/layer_paint.py, tools/artpipe/layer_fill_shared.py, tools/artpipe/draft_join.py, tools/artpipe/layer_check.py, tools/artpipe/layer_cleanup.py, tools/artpipe/joint_guard.py]
verified: f4ca6e35a
---
# Block: hidden fill (CPU methods, band and check)
Read when: changing CPU hidden-pixel fill, model completion checks, rest checks or motion review.

- `layer_fill.fill_layers` fills hidden pixels on CPU. `layer_fill_shared.py` prepares model completion candidates and `draft_join.py` joins candidate paint with the source. `layer_fill_check.measure` reports boundary and seam clues; low join error does not prove what belongs in a fully hidden region, so keep all candidates until the caller picks one.
- `layer_cleanup.py` handles resting composites, `layer_check.py` records per-layer rest and move findings (rim colour, holes, joint seams), and `joint_guard.py` handles gaps near moving joints.
- Compare methods on fixed sources and seeds (known-answer layer sets measure hidden pixels directly; otherwise retain candidates and report failures). See [rounds](layer-rounds.md) for model drafts and [layers](layers.md) for the saved format.

Use `./art describe layerfill --full` for options/outputs and `tools/dev/art-dev bench layerfill --list` to preview cases ([Bench](../process/BENCH.md)).
