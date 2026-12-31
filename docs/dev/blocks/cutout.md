---
audience: dev
covers: [tools/artpipe/cutout.py, tools/artpipe/cutout_models.py, tools/artpipe/pixelmatte.py, eval/artpipe/blocks/cutout/]
verified: f4ca6e35a
---
# Block: cutout
Read when: changing the cutout block or its bench

Start at `cutout.py` for alpha and engine selection and `cutout_models.py` for the model catalog. Inspect the silhouette and internal openings. Hair, cables and thin tips can be lost. A requested group can come out incomplete. The suite measures alpha, boundary quality and results over backgrounds.

Use `./art describe cutout --full` for the options and outputs.

Use `tools/dev/art-dev bench cutout --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
