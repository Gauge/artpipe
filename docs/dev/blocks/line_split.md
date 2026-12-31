---
audience: dev
covers: [tools/artpipe/line_split.py, tools/artpipe/capabilities/line_split/, eval/artpipe/blocks/linesplit/, eval/artpipe/test_line_split.py]
verified: f4ca6e35a
---
# Block: line_split
Read when: changing the line-art split, its line search or its bench

`line_split.split` separates a raster drawing into lines and colour. The suite checks recomposition and extraction separately. Fine dark texture in a photograph can be read as a line. Use the line and colour outputs when evaluating the extraction.

Use `./art describe line_split --full` for the options and outputs.

Use `tools/dev/art-dev bench linesplit --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
