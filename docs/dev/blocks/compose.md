---
audience: dev
covers: [tools/artpipe/compose.py, tools/artpipe/raster_layers.py, tools/artpipe/capabilities/compose/, eval/artpipe/blocks/compose/, eval/artpipe/test_compose.py]
verified: 4f35f1ff4
---
# Block: compose
Read when: changing the compose block or its bench

Change stacking, transforms and layer blending in `compose.py`. `raster_layers.py` handles layer blending and file handling. The suite compares pixels with the answer key and tests blend, opacity and export cases.

Use `./art describe compose --full` for the options and outputs.

Use `tools/dev/art-dev bench compose --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
