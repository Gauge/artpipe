---
audience: dev
covers: [tools/artpipe/vectorise.py, tools/artpipe/planar.py, eval/artpipe/blocks/vectorise/]
verified: f4ca6e35a
---
# Block: vectorise
Read when: changing the vectorise block or its bench

`vectorise.py` traces raster regions and `planar.py` handles planar shapes. Flat and pixel art are the best fit. Fine texture and close colours can merge, and photos can produce excessive paths. The suite checks rasterized shape and colour against the input.

Use `./art describe vectorise --full` for the options and outputs.

Use `tools/dev/art-dev bench vectorise --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
