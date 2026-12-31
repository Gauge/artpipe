---
audience: dev
covers: [tools/artpipe/layerset.py, tools/artpipe/layer_tree.py, tools/artpipe/layer_motion.py, tools/artpipe/layer_cleanup.py, tools/artpipe/capabilities/layerexport/, tools/artpipe/capabilities/livesplash/, tools/artpipe/peel.py]
verified: 33f852f9c
---
# Layer format
Read when: reading or writing a layered picture.

Status: the saved layer stack and part tree are implemented.

- `layerset.json` uses `artpipe.layerset/1`. It names rasters, order, blend and completion information. `layerset.py` loads and saves the stack and checks declared digests.
- `tree.json` uses `artpipe.parttree/1`. It describes a part's parent, role, position and motion. `layer_tree.py` reads, validates and updates these rows. A grouping row may have no raster.
- A layer and its tree row share a name. When the layer stack carries a tree, its manifest records the tree digest. Move the folder with its sidecars when testing an export.

## Motion and export

`layer_motion.py` reads carriers, pivots and motion definitions. Inspect a rest pose and positions within the requested range. Before changing an exporter, consult `./art describe layerexport --full` for available formats and check which semantics the result preserves. For the rendered source and layer handoff see [builder fields](LAYERS-FIELDS.md).

## Related figure implementation

| Module | Design note |
|---|---|
| `peel` | changes: one view, any canvas, no body needed, limits in shares of the figure, draws through the step's runner |
