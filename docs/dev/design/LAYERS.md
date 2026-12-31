---
audience: dev
covers: [tools/artpipe/layer_steps.py, tools/artpipe/layer_rounds.py, tools/artpipe/layer_discover.py, tools/artpipe/layer_people.py, tools/artpipe/part_split.py, tools/artpipe/peel.py]
verified: 33f852f9c
---
# Layer decomposition
Read when: changing the order or boundaries of layer work.

Status: layer proposals, rounds and staged review are implemented. Complex scene splits can lose thin details, and motion can expose gaps or seams.

Start with the [caller workflow](../../artpipe/LAYERS.md). `layer_discover.py` prepares proposals; `layer_steps.py` passes caller changes, inputs and engine selection into the applicable operation. `layer_rounds.py` plans and applies front-to-back rounds when the job uses that method. The [layer format](LAYERS-FORMAT.md) records the result.

Each round works on candidate coverage and hidden paint. Keep the source, seen pixels and drafts available. A clean rest pose can hide weak paint. Check what a part reveals when moved. See [hidden paint and checks](LAYERS-PAINT.md).

## Figure design

The character steps take clothes off outermost first and complete what lay under each. A scene goes the same way.

1. List what is worn, outermost first, with `lies`, `binding`, `openings` and `over`. Settle each crossing by its place.
2. Take off item, bag, hat, coat and so on with `peel` on one view. The garment that covers trunk or hips with nothing
   listed under it is the base.
3. Find joints once, on the body. **Clothes borrow the body's joints**: a completed garment is divided where the body
   bends, and each piece hangs on the body part inside it. So sleeve, shirt and arm turn about one point.
4. Pieces keep `of` (their garment) and `parent` (their carrier). Cloth that hangs free (coat tail, skirt, cape) is one
   `bend` piece from its seam and is not cut at the knee.

Photographs of real people end at their innermost clothes, with no body below, whatever age is given. A made-up character
in a realistic style is a character like any other: the plain body below the base comes from the character steps, with
their own check. Whether a realistic figure is made up is the caller's to say; until then it counts as a photograph.

Use the source and the caller's part and motion descriptions to choose the next stage. `layer_people.py` and `part_split.py` are starting points for automatic part proposals. Inspect the result before relying on its part names or pivots.
