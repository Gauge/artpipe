---
audience: dev
covers: [tools/artpipe/relight.py, tools/artpipe/relight_redraw.py, tools/artpipe/capabilities/relight/, eval/artpipe/blocks/relight/]
verified: f4ca6e35a
---
# Block: relight (new lights on any picture, layer stack or flat-lit folder)
Read when: changing the relight block, its light model or its bench

`relight.py` applies light to the source maps. `relight_redraw.py` handles model redrawing. The bench uses known maps for comparison. Whole-picture estimates can look weak, while redrawing may change tone or lose detail. See [light split](light_split.md) for generating albedo and normals.

Use `./art describe relight --full` for the options and outputs.

Use `tools/dev/art-dev bench relight --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
