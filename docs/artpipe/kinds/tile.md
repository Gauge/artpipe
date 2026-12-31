---
audience: caller
covers: [tools/artpipe/visual.py, tools/artpipe/tile_redraw.py, tools/artpipe/tile_period.py, tools/artpipe/gapfill.py]
verified: 4f35f1ff4
---
# tile: a picture that repeats
Read when: removing seams, or making a pattern from a formula

Fields and defaults: `./art describe tile`.

`tile` makes opposite edges meet and writes `repeat-check.png`. A regular pattern such as brick is cropped to whole repeats. Where opposite edges differ, a copy shifted by half covers the borders, cut where the two differ least, so some details appear twice. The border-cut path does not average opposite edge pixels together, and an already periodic tile is preserved. This needs no card and is the default.

A measured pixel tile keeps its exact palette. If the wrap measure still finds a seam, the result names it and asks you to inspect `repeat-check.png`. The shifted-cross redraw does not preserve an exact pixel palette.

## Whole pieces at the border: `redraw`

The cut goes through stones, tiles and boards that lie on it. Set `redraw: true` to generate the cross over both seams so that whole pieces can lie there. For example, set `edit_engine: "klein"` and use the steps, sampler and scheduler from the plan's `liked` settings. This is useful for pebbles, bark, roof tiles, planks and patterns of small motifs.

- It needs ComfyUI and a compatible GPU. It makes up to four versions, until one is filled and lines up. `./art doctor` gives the time and memory for your machine.
- The cross covers 19% of each side. From there the new part may reach up to an eighth of the side further, to run between pieces. The rest of the picture stays exactly as it is. Above 2 megapixels the cross is generated smaller and enlarged.
- `prompt` says what the picture shows.
- Few large motifs, such as leaves as big as a third of the picture, come out badly either way. Try generating such a print with `tileable` and inspect the repeats.
- When no version is good the border is cut, and the result says so. A regular pattern that can be cropped to whole repeats is cropped, without a model. A picture with holes is always cut.

The `material` goal generates a surface; inspect it, then follow with `tile` and `normalmap`.

## Periodic fields

```json
{"goal":"tile","seed":17,"size":[256,128],"field":{"layers":[{"shape":"disc","repeat":[8,4],"radius":0.42},{"shape":"wave","repeat":[8,1],"offset":[0.25,0],"op":"multiply"}],"stops":[[0,"#283145"],[1,"#f4c265"]]}}
```

Use `tile` for a single linear grayscale PNG, or add increasing [position, "#rrggbb"] stops for an sRGB image. Size defaults to the input dimensions. In `materialset` pbr mode the same field supplies height before color mapping. Layer values are sampled at texel centres with no edge correction. Inspect repeat-check.png and the wrap steps and slope changes in field.json or materialset.json. Opposite edge samples represent adjacent positions.

- Use `disc`, horizontal `wave`, horizontal sawtooth `gradient`, `constant`, seeded `noise`, input `alpha` or `distance`. Distance falls from one on alpha ≥ 0.5 to zero at radius × shorter image side, including across wraps. Disc radius is in cell units. Both radii default to 0.25.
- `repeat` gives integer counts [x,y] from 1 to 1024. For noise those counts specify lattice cells across one periodic field. Choose counts dividing the resolution for pixel-aligned repetitions. `offset` shifts sampling in periods (noise uses lattice cells).
- Each layer scales by `amount` from zero to one. After the first layer, combine with `op` using multiply (default), add, subtract, min or max. The result clamps to [0,1] after each operation.
