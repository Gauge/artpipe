---
audience: dev
covers: [tools/artpipe/layer_depth.py, tools/artpipe/layer_matte.py, tools/artpipe/layer_build.py, tools/artpipe/layer_discover.py, tools/artpipe/layer_people.py, tools/artpipe/layer_shadow.py, tools/artpipe/layer_fill_model.py, tools/artpipe/layer_steps.py, tools/artpipe/layer_rounds.py, tools/artpipe/layer_import.py, tools/artpipe/part_split.py, tools/artpipe/peel.py, tools/artpipe/capabilities/layeredge/, tools/artpipe/capabilities/layerorder/, tools/artpipe/capabilities/layershadow/, tools/artpipe/capabilities/layerfill/, tools/artpipe/capabilities/layerclean/, tools/artpipe/capabilities/layerexport/, tools/artpipe/capabilities/layerise/, eval/artpipe/blocks/layerise/, eval/artpipe/blocks/layeredge/, eval/artpipe/blocks/layershadow/, eval/artpipe/blocks/layerorder/]
verified: f4ca6e35a
---
# Block: layering (decomposition steps, model fill, import check)
Read when: changing how a picture is split into layers, a layering capability, model fill engines or decomposition order.

Start with the [caller workflow](../../artpipe/LAYERS.md), [find, own and order](layer-find.md), and [rounds and hidden paint](layer-rounds.md). `layer_discover.py` prepares proposals; `layer_steps.py` routes caller inputs and engines; `layer_rounds.py` runs front-to-back rounds; `layer_depth.py`, `layer_matte.py` and `layer_shadow.py` supply depth, edge and shadow cues; `layer_import.py` checks exported stacks. See [layer format](../design/LAYERS-FORMAT.md), [single-layer edits](layer-work.md), [hidden fill and checks](layer_fill_check.md) and [layers](layers.md).

- **Peeling and figure joints:** Remove garments outermost first (`lies`, `binding`, `openings`, `over`) via `peel` down to the innermost base garment covering trunk/hips. Find joints once on the body so clothes borrow the body's joints (`of` garment, `parent` carrier); free-hanging cloth (skirt, cape, coat tail) stays one `bend` piece from its seam. `layer_people.py` and `part_split.py` propose parts; inspect before trusting names or pivots, and check moved poses since clean rest poses hide weak paint.
- **Real-person boundary:** Photographs of real people end at their innermost clothes, with no body below, whatever age is given. A made-up character in a realistic style is a character like any other: the plain body below the base comes from the character steps, with their own check. Whether a realistic figure is made up is the caller's to say; until then it counts as a photograph.

Use `./art describe layerise --full` for options/outputs and `tools/dev/art-dev bench layerise --list` to preview cases ([Bench](../process/BENCH.md)).
