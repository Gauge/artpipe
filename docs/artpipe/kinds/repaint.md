---
audience: caller
covers: [tools/artpipe/repaint.py, tools/artpipe/visual.py, tools/artpipe/paint_join.py, tools/artpipe/extend_blend.py, tools/artpipe/capabilities/repaint/]
verified: 48000f9b4
---
# Plan a repaint
Read when: changing a selected area or extending a canvas

Supply `input`, `prompt` and one of `mask` (grayscale), `box` ([left, top, right, bottom]),
`element` (a named part or foreground), or `pad` ([left, top, right, bottom] added pixels).
For an object that should leave the picture, see [removal](../REMOVALS.md). For a new or replacement object guided by its name, see [edit](edit.md#add-or-replace-one-thing). Use repaint when you can mark the region you want to change.
Extending flat or pixel art can soften colours or break the pixel grid.
White edits and black preserves. A surface change that keeps the object's shape uses
`method: surface`; `method: reshape` permits a different outline on opaque pictures.
For colour alone, name the desired colour in `prompt`; `paste_check` allows the colours it asks for. Colours the words keep, replace or only point at ("keep the red roof", "the red door") are still flagged. Add hex values in `intended_colours`, for example `["#357856"]`, to pin exact shades or lock them with `colour_mode: "lock"`. With `intended_colours` and no method or engine, existing jobs keep `paint`. Name `method: surface` or `method: fill` to use the palette there.
For a CPU colour remap of an existing selection, use
[recolour](../workflows/images.md#one-image-several-colourways).
Other methods include `fill` for replacement and `mend` for a defect.
Set `method` explicitly on masked `repaint` (`paint`, `fill`, `surface`, `reshape`, or `mend`); when omitted, `./art plan` stops and asks rather than guessing from prompt words. `fill` keeps the source picture's checkpoint, LoRAs, sampler, cfg and prompt when known, otherwise Klein. Optional installed helpers (`inpaint_model`, `inpaint_controlnet`) are named in the plan and never added automatically. See [method selection](repair.md#name-the-method).

`./art route repaint` shows engines, settings and fit. `./art describe repaint` gives
the exact fields. A redraw can change any visible feature inside the editable region. In a masked edit on the same canvas, repaint preserves pixels outside the edited region. Use `protect` for areas inside a wide selection that must stay.
Review `paste.json` and compare at delivery size. If `seam_band` is high, inspect
`paste_check.seam_band_box` first ([left, top, right, bottom] in output pixels).
An outline that Klein's whole redraw also has there does not count. A straight cut
or old paint left along the mask does: widen the mask to hold the whole thing.
Check for a separate join, halo or shifted edge before changing the mask.
Use several intended hex colours when the material includes distinct shades.
The detail score can also rise when the request adds texture.

[Full repaint contract](../../../tools/artpipe/capabilities/repaint/README.md)
covers engine constraints, edge checks, local sampling and extension. For a speck left in a good removal, use `method: mend` with a box for context and a tighter `fault_box` or `fault_mask` for the paste.
