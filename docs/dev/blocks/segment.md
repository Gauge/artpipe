---
audience: dev
covers: [tools/artpipe/segment.py, eval/artpipe/blocks/segment/]
verified: 4f35f1ff4
---
# Block: segment
Read when: changing the segment block or its bench

`segment.py` finds masks from text or geometric input and validates what each engine accepts. A brief may need a box or points to distinguish touching objects. The suite measures mask overlap with known regions.

Use `./art describe segment --full` for the options and outputs.

Use `tools/dev/art-dev bench segment --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
