# layerclean

Clean layer edges: solve edge colours against the layers below, move specks, bleed colour, restore exact pixels.

Read when: cleaning layer edges, removing background fringe and specks, and restoring exact resting compositing after [layerfill](../layerfill/README.md). Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) for the full workflow.

## Clean a layer set

Pass `layerset` and the original `input` image. Run `layerfill` before `layerclean` so lower layers hold filled colours beneath upper edges.

```sh
./art plan '{"steps":[{"id":"clean","kind":"layerclean","layerset":"@RUN:fill/layerset.json","input":"input/still.png"}]}' --save clean-layers
```

`layerclean` runs on the processor and applies four passes controlled by options:

- `unmix` (default `true`): solves soft edge colours and converts hard-cut outer edges over opaque lower layers to partial opacity (`plate_edges` and `plate_edges.skipped` in `cleanup.json`).
- `specks` (default `true`): moves islands smaller than `min_island` pixels (default `16`) to a surrounding layer while keeping the largest island and isolated islands.
- `fringe` (default `false`): drops faint unexplained edge pixels.
- `bleed` (default `2`): bleeds edge colour outward under transparent pixels to prevent dark fringes when scaled.

After cleanup, any pixel whose resting composite differs from `input` by more than 1 of 255 is corrected on the dominant visible normal layer (or split across visible normal layers divided by Multiply layers above when no 8-bit value fits). Leave `pixel_art` unset to auto-detect pixel art, or pass `true`/`false` to override.

Inspect every layer on black, white and a contrasting plate; pale or dark seams can still remain where cutouts meet or where the underlying fill is inaccurate.

## Review

Place each layer on black and on white: no halo, no specks.

Run `./art describe layerclean --full` for fields, defaults, outputs and requirements.
