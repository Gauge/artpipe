---
audience: dev
covers: [tools/artpipe/layer_depth.py, tools/artpipe/layer_matte.py, tools/artpipe/layer_build.py, tools/artpipe/layer_shadow.py, tools/artpipe/layer_fill_model.py, tools/artpipe/layer_steps.py, tools/artpipe/layer_import.py, tools/artpipe/part_split.py, tools/artpipe/capabilities/layeredge/, tools/artpipe/capabilities/layerorder/, tools/artpipe/capabilities/layershadow/, tools/artpipe/capabilities/layerfill/, tools/artpipe/capabilities/layerclean/, tools/artpipe/capabilities/layerexport/, tools/artpipe/capabilities/layerise/, eval/artpipe/blocks/layerise/, eval/artpipe/blocks/layeredge/, eval/artpipe/blocks/layershadow/, eval/artpipe/blocks/layerorder/]
verified: 4f35f1ff4
---
# Block: layering (decomposition steps, model fill, import check)
Read when: changing how a picture is split into layers, a layering step capability, the model fill engines or

Start with [find, own and order](layer-find.md), then [rounds and hidden paint](layer-rounds.md). `layer_steps.py` connects those operations to the layer capabilities. `layer_depth.py`, `layer_matte.py` and `layer_shadow.py` supply depth, edge and shadow information. `layer_import.py` checks how an export imports. Use [single-layer edits](layer-work.md) for changes to a finished stack and [layers](layers.md) for the format.

Use `./art describe layerise --full` for the options and outputs.

Use `tools/dev/art-dev bench layerise --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
