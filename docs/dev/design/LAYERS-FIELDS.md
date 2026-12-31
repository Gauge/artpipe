---
audience: dev
covers: [tools/artpipe/layer_fields.py, tools/artpipe/layer_build.py, tools/artpipe/layer_rounds.py, tools/artpipe/layer_whole_edit.py, tools/artpipe/layer_tree.py]
verified: 4f35f1ff4
---
# Layer builder fields
Read when: passing masks, painted pixels or geometry into a layer set.

Status: used by layered picture operations. See the [layer format](LAYERS-FORMAT.md) for saved artifacts.

`layer_build.assemble` accepts candidate rows and an optional tree. An ownership mask, an explicit alpha or resolved RGBA can supply pixels for a row. Keep the masks and layer names registered to the source canvas. `layer_fields.py` distinguishes shared fields from extra metadata and records where inputs came from.

For a layer with hidden paint, retain both visible pixels and the new proposal. See [work on one layer](../blocks/layer-work.md) for choosing from saved `whole` proposals and [rounds](../blocks/layer-rounds.md) for staged work. Check both the resting composite and a pose that shows the proposed hidden pixels.

A layer can name an opening mask in `clip_to` on its tree row. The mask follows its own pose. For shadow and reflection plates use the inputs and outputs in `./art describe layershadow --full`. Evaluate the plate and the moved effect together.
