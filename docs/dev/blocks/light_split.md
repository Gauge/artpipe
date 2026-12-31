---
audience: dev
covers: [tools/artpipe/light_split.py, tools/artpipe/light_models.py, tools/artpipe/flatlit.py, eval/artpipe/blocks/lightsplit/]
verified: 4f35f1ff4
---
# Block: light_split (albedo, shading, highlight, normals and light per layer; flat-lit export)
Read when: changing the light split, its model engines, the `artpipe.flatlit/1` export or its bench

`light_split.py` estimates albedo, shading, highlights and normals. `light_models.py` connects model engines. `flatlit.py` writes the flat-lit package. [Rendered answer keys](lightkeys.md) supply exact maps for measuring the split. Passing on known geometry does not establish quality on estimated maps or arbitrary pictures.

Use `./art describe light_split --full` for the options and outputs.

Use `tools/dev/art-dev bench lightsplit --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
