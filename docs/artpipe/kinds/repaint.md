---
audience: caller
covers: [tools/artpipe/repaint.py, tools/artpipe/visual.py, tools/artpipe/paint_join.py, tools/artpipe/extend_blend.py, tools/artpipe/capabilities/repaint/]
verified: 7752c897f
---
# Plan a repaint
Read when: changing a selected area or extending a canvas

Supply `input`, `prompt` and exactly one of `mask` (grayscale: white edits, black preserves), `box` (`[left, top, right, bottom]` pixels), `element` (a named part or `foreground`), or `pad` (`[left, top, right, bottom]` added pixels). Extending flat or pixel art can soften colours or break the pixel grid. Masks and boxes count pixels of the picture as shown, with a photo’s orientation applied. `outline_only: true` shows the selection without a method or model.

Use repaint when you can mark the area to change. For removing an object, see [removal](../REMOVALS.md). For adding or replacing a whole object by name, see [edit](edit.md#add-or-replace-one-thing). For a CPU colour remap of a selection, see [recolour](../workflows/images.md#one-image-several-colourways).

Set `method` explicitly on masked `repaint` (`paint`, `fill`, `surface`, `reshape` or `mend`); omitting it (without a non-Klein `engine` or paint-only option) stops `./art plan` to ask rather than guessing from prompt words.

- `fill` replaces the masked area, keeping the source picture's checkpoint, LoRAs, sampler, `cfg` and (when omitted) prompt when known, else Klein.
- `surface` changes material or colour while keeping shape; `reshape` allows a new outline on opaque pictures.
- `mend` fixes stains, scratches or a speck left after removal (use a wider `box` for context and a tighter `fault_box` or `fault_mask` for the paste).
- Optional installed SDXL helpers (`inpaint_model`, `inpaint_controlnet`) are named in the plan and never enabled automatically. See [method selection](repair.md#name-the-method).

Name desired colours in `prompt`: `paste_check` allows asked-for colours while flagging colours mentioned only to keep, replace or locate ("keep the red roof", "the red door"). Add hex values in `intended_colours` (for example `["#357856"]`, using several shades for varied materials) to allow exact colours, or lock them with `colour_mode: "lock"`.

`./art route repaint` shows engines, settings and fit; `./art describe repaint --full` lists all fields. Everything under the mask is regenerated while unmasked pixels stay byte-identical, except `method: reshape`, which can also paste where a new shape extends past the old outline; use `protect` to preserve areas inside a wide selection.

```sh
./art plan '{"goal":"repaint","input":"input/picture.png","element":"hat","method":"fill","prompt":"a red cap","seed":17}' --save hat-fill
./art doctor --job hat-fill
```

Review `paste.json` at delivery size. When `seam_band` is high, inspect `paste_check.seam_band_box` (`[left, top, right, bottom]` in output pixels): widen the mask for a straight cut or leftover paint, ignore an outline matching Klein's whole redraw, and expect higher detail scores when adding texture. See the [repaint contract](../../../tools/artpipe/capabilities/repaint/README.md) for engine limits, edge checks and extension rules.
