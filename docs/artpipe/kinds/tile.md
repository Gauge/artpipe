---
audience: caller
covers: [tools/artpipe/visual.py, tools/artpipe/tile_redraw.py, tools/artpipe/tile_period.py, tools/artpipe/gapfill.py]
verified: eac92cad8
---
# tile: a picture that repeats
Read when: removing seams, or making a pattern from a formula

Fields and defaults: `./art describe tile`.

`tile` joins opposite edges on CPU (no GPU needed by default) and writes `repeat-check.png`. Regular patterns (such as brick) crop to whole repeats; already periodic tiles stay unchanged; mismatched borders are bridged by a half-shifted copy cut along a minimum-difference seam (some details can repeat, without averaging opposite edges). Measured pixel-art tiles preserve their exact palette and warn if a wrap seam remains.

```sh
./art plan '{"goal":"tile","input":"input/stone.png","seed":17}' --save stone-tile
```

## Whole pieces at the border: `redraw`

Set `redraw: true` (with e.g. `edit_engine: "klein"` and liked sampling settings) to regenerate a cross covering 19% of each edge (reaching about 1/8 further to route between pieces, keeping the rest byte-identical) so whole pebbles, bark, roof tiles or planks bridge the seam without slicing them.

- Requires ComfyUI and a GPU (`./art doctor` shows fit); generates up to four attempts until filled and aligned, downscaling above 2 MP. Does not preserve an exact pixel-art palette.
- Describe the texture in `prompt`. Very large motifs (~1/3 of canvas) perform poorly either way — generate with `tileable` instead.
- Falls back to border-cut if no attempt succeeds; croppable regular patterns and images with holes always skip the model. For surfaces, generate with goal `material`, inspect, then chain `tile` and `normalmap`.

## Periodic fields

```json
{"goal":"tile","seed":17,"size":[256,128],"field":{"layers":[{"shape":"disc","repeat":[8,4],"radius":0.42},{"shape":"wave","repeat":[8,1],"offset":[0.25,0],"op":"multiply"}],"stops":[[0,"#283145"],[1,"#f4c265"]]}}
```

Generates a linear grayscale PNG or an sRGB image via increasing `[position, "#rrggbb"]` `stops` (`size` defaults to input; in `materialset` `pbr` mode the same `field` drives height). Inspect `repeat-check.png` and wrap metrics in `field.json` or `materialset.json`.

- Shapes: `disc` (radius in cells), horizontal `wave`, sawtooth `gradient`, `constant`, seeded `noise`, input `alpha`, or `distance` (falls from 1 on `alpha >= 0.5` to 0 at `radius × shorter side` across wraps; default radius `0.25`).
- `repeat: [x, y]` (`1..1024`; lattice cells for `noise`; divide resolution cleanly for pixel alignment) and `offset` (periods; for `noise` a fraction of a lattice cell, whole cells change nothing).
- Scale layers by `amount` (`0..1`) and combine with `op` (`multiply` default, `add`, `subtract`, `min`, `max`), clamping to `[0, 1]` after each op.
