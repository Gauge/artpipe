---
audience: dev
covers: [tools/artpipe/layerset.py, tools/artpipe/layer_tree.py, tools/artpipe/layer_motion.py, tools/artpipe/layer_cleanup.py, tools/artpipe/layer_fields.py, tools/artpipe/layer_build.py, tools/artpipe/layer_rounds.py, tools/artpipe/layer_whole_edit.py, tools/artpipe/capabilities/layerexport/, tools/artpipe/capabilities/livesplash/, tools/artpipe/peel.py]
verified: 5cb620e86
---
# Layer format and builder fields
Read when: reading, building or exporting a layered picture.

Status: implemented across layered picture operations.

- `layerset.json` (`artpipe.layerset/1`, `layerset.py`) names rasters, order, blend and completion metadata and checks declared digests.
- `tree.json` (`artpipe.parttree/1`, `layer_tree.py`) records each part's parent, role, position and motion; grouping rows may lack a raster. A layer and its tree row share a name, and `layerset.json` records the tree digest. Move the folder with its sidecars when testing an export.
- `layer_build.assemble` accepts candidate rows and an optional tree (using ownership masks, explicit alpha or resolved RGBA registered to the source canvas); `layer_fields.py` separates shared fields from extra metadata and tracks provenance. Retain both visible pixels and hidden-paint proposals ([work on one layer](../blocks/layer-work.md), [rounds](../blocks/layer-rounds.md)), checking both rest and posed composites.
- A tree row can name an opening mask in `clip_to` (follows its own pose). For shadow and reflection plates see `./art describe layershadow --full`.
- `layer_motion.py` reads carriers, pivots and motion definitions. Before changing an exporter, check `./art describe layerexport --full` for supported formats and preserved semantics.

## Related figure implementation

| Module | Design note |
|---|---|
| `peel` | one view, any canvas, no body required, limits in shares of the figure, generates through the step's runner |
