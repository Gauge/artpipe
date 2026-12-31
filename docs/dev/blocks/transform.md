---
audience: dev
covers: [tools/artpipe/transform.py, tools/artpipe/transform_grid.py, eval/artpipe/blocks/transform/]
verified: 4f35f1ff4
---
# Block: transform
Read when: changing the transform block or its bench

`transform.py` applies ordered operations and records the coordinate mapping. `transform_grid.py` shares alignment logic with pixel-art tools. Check the order of operations and the effect on an accompanying mask before changing the mapping.

Use `./art describe transform --full` for the options and outputs.

Use `tools/dev/art-dev bench transform --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
