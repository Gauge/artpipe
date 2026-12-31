---
audience: dev
covers: [tools/artpipe/layer_discover.py, tools/artpipe/layer_own.py, tools/artpipe/layer_parts.py, tools/artpipe/layer_again.py, tools/artpipe/layer_sets.py, tools/artpipe/layer_ground.py, tools/artpipe/layer_runs.py, tools/artpipe/capabilities/layerfind/, eval/artpipe/blocks/layerfind/]
verified: f4ca6e35a
---
# Block: find, own, order
Read when: changing how the things in a picture are found, which pixel belongs to whom, or who is in front

`layer_discover.propose` finds candidate objects. `layer_own.settle` assigns pixels and `layer_order.py` handles ordering. `layer_again.py` reads revised proposals. Touching items and fine boundaries can be ambiguous. See [layering](layering.md) for the order of steps.

Use `./art describe layerfind --full` for the options and outputs.

Use `tools/dev/art-dev bench layerfind --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
