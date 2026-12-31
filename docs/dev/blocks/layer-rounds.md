---
audience: dev
covers: [tools/artpipe/layer_rounds.py, tools/artpipe/layer_answers.py, tools/artpipe/layer_stops.py, tools/artpipe/layer_saves.py, tools/artpipe/layer_paint.py, eval/artpipe/test_layer_rounds.py, tools/artpipe/layer_fill_shared.py, tools/artpipe/layer_steps.py, eval/artpipe/blocks/layerise/]
verified: f4ca6e35a
---
# Block: rounds and hidden paint
Read when: changing how `layerise` lifts things off a picture, or how the place behind a lifted thing is painted and judged.

`layer_rounds.plan` groups work and `layer_rounds.run` carries it out. `layer_steps.run_rounds` connects rounding to the capability. `layer_answers.py` and `layer_saves.py` handle decisions and saved work. `layer_paint.py` and `layer_fill_shared.py` handle hidden-paint drafts. Large scenes may stop for review after lifting only part of the picture. See the [caller procedure](../../artpipe/LAYERS.md) for the fields that continue a run.

Use `./art describe layerise --full` for the options and outputs.

Use `tools/dev/art-dev bench layerise --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
