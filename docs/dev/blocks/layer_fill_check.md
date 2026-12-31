---
audience: dev
covers: [tools/artpipe/layer_fill.py, tools/artpipe/layer_fill_check.py]
verified: 4f35f1ff4
---
# Block: hidden fill (CPU methods, band and check)
Read when: changing how hidden pixels are filled on the CPU, or what is noted about a bad model fill

`layer_fill.fill_layers` estimates missing pixels using existing layer data. `layer_fill_check.measure` records clues about seams, edges and the proposed paint. A plausible estimate can still be wrong. Use [rounds](layer-rounds.md) for model drafts and [layers](layers.md) for the saved format.

Use `./art describe layerfill --full` for the options and outputs.

Use `tools/dev/art-dev bench layerfill --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
