---
audience: dev
covers: [tools/artpipe/occlusion_fill.py, tools/artpipe/item_occlusion.py, tools/artpipe/item_draw.py, tools/artpipe/layer_fill.py, eval/artpipe/test_occlusion_fill.py]
verified: 96a19ab96
---
# Completing a narrow surface behind a crossing
Read when: changing or testing the helper that estimates paint behind an overlapping object.

## Contract

`complete_occlusion(rgb, visible, hidden, *, support=None)` in
[tools/artpipe/occlusion_fill.py](../../../tools/artpipe/occlusion_fill.py) takes a height-by-width image with three unsigned 8-bit colour channels. `visible`, `hidden` and optional `support` are boolean arrays of the same height and width. Set `hidden` to the expected extent of this surface behind the crossing. A full mask of the foreground object can include unrelated surfaces. Keep the original masks and note uncertainty about the ordering. A gap between folds can look like an overlap. `support` restricts which visible pixels can supply colour.

The function returns a dictionary.

- `rgba` contains unsigned 8-bit red, green, blue and alpha values. Visible pixels keep their colour. Visible and generated pixels are opaque. Other pixels are zero.
- `generated` marks filled hidden pixels. The visible surface wins where masks overlap. Generated paint never supplies colour for another gap.
- `status` is `none` for an empty request without overlap, `complete` for supported continuations and `uncertain` for overlapping masks, weak or conflicting evidence, or a fallback. `complete` measures the continuation given these masks. It cannot establish which surface lies in front. An uncertain proposal can be partial or empty.
- `evidence` is safe to serialize as JSON. It contains the overlap count and one entry per gap. Check the method and reason before using uncertain paint.

## Extend or test

`item_occlusion.continue_under` applies a complete fill only when it covers exactly the hidden area. `item_draw` can fall back to a fill it marks as unproven. The helper samples paired edges across each gap. Change that calculation in `_profile` or gap selection in `_complete`. When the evidence is insufficient, the smooth fill in `tools/artpipe/layer_fill.py` can preview a gap with supporting paint on both sides. Keep uncertain proposals separate from accepted artwork.

Run the [test_occlusion_fill module](../../../eval/artpipe/test_occlusion_fill.py) with the interpreter and command in the [developer guide](../README.md#environment). When changing colour estimation, withhold known paint behind a mask and compare only the proposed piece, including alpha and preservation of the observed pixels. The foreground can hide an error when the scene is reassembled.
