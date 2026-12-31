---
audience: caller
covers: [tools/artpipe/autotile*.py]
verified: 4f35f1ff4
---
# autotile: map tiles whose edges join
Read when: building a terrain tile set

Check all joins in your map. Even a repeating swatch can produce visible joins.

Compose a `blob47` (default, 47-tile corner-gated blob) or `edge16` (16-tile Wang edge) tileset on CPU from matching-dimension `input` (base) and `transition` swatches plus an optional grayscale `mask`. See `workflows/artpipe/autotile.json` for a full texture-to-tileset recipe.

```sh
./art make autotile '{"input":"input/base.png","transition":"input/edge.png","mode":"blob47","tile_size":64,"corner_rule":"round"}'
./art make autotile '{"input":"input/base.png","transition":"input/edge.png","mode":"edge16","margin":2,"spacing":4,"extrude":true,"feather":"hard"}'
```

- Generate a swatch as `"dark cracked rock with lava seams, surface filling the whole picture edge to edge, seen straight from above, even all over, no objects"`. "Game texture" gives a framed scene or a disc that repeats in every tile. Look at `preview.png`: a swatch with a rim or one striking spot shows as a grid.
- Set `even_light: true` for generated or photographed swatches. It takes out light that falls off across the swatch and makes it repeat, which can reduce a visible grid. For a swatch seen at a slant, cut its plane out with [phototile](../../../tools/artpipe/capabilities/phototile/README.md) first.
- Explicit options: `mode` (`blob47` or `edge16`), `tile_size` (`N` or `[w, h]`, default swatch size), `margin`/`spacing` (px, default `0`), `columns`, `corner_rule` (`round`, `square`, or `bevel`), `border` (`(0, 0.5]`, default `0.25`), `feather` (`smooth`, `linear`, or `hard`; omitted selects `hard` automatically when both swatches measure as pixel art, otherwise `smooth`), `extrude` (requires `margin >= 1` and `spacing >= 2`), `name`, and `preview`.
- Outputs `tileset.png`, `autotile.json` (256-entry `mask_to_tile` clockwise `[N, NE, E, SE, S, SW, W, NW]` lookup), and optional seam-check `preview.png`.

## Alternate tiles against supplied edges

Add `signatures` to build only named four-sided combinations. This selects `mode:"custom"`. Use matching source dimensions and tiles at least 5×5.

```json
{"goal":"autotile","input":"center.png","transition":"ground.png","seed":17,
 "edge_sources":{"path":{"input":"neighbor.png","side":"E"}},
 "signatures":[{"edges":{"N":"transition","E":"path","S":"transition","W":"path"},"mask":"stripe.png","variants":3}]}
```

- Each edge takes a label. `base` and `transition` sample the original swatches. Other names use `edge_sources`. Omit `side` to sample N for horizontal and W for vertical edges. Samples run left to right or top to bottom and must fit the edge length.
- A custom mask directly mixes the interiors, white for input and black for transition. It defaults to white. A signature can override the job mask. A variant can override either. Supply a count for the original plus seeded wrapped offsets or an explicit list such as `[{},{"input":"other.png","mask":"bend.png"}]`. Uniform swatches can repeat.
- `border` and `feather` control the inward blend. Hard feather uses nearest resizing for swatches, masks, and downscaled previews. Two outer pixels stay fixed. Where 2×2 endpoints disagree, one shared endpoint wins. Inspect `corner_overrides` for replacements and check for mirrored texture near joins.
- With omitted `feather`, two measured pixel-art swatches automatically select `hard`; continuous photo swatches keep `smooth` and Lanczos resampling. `autotile.json` records the choice and its measurement report. An explicit `feather` always wins; a non-hard choice on measured pixel art adds a warning without overriding it.
- In `autotile.json`, each tile carries `edges`, zero-based signature and variant indices, and its offset. `edge_checks` tests all equal-label E/W and S/N pairs including self at native and half size (BOX, rounded up). A mismatch fails the step. Each group pairs every first index with every second. A zero count means no opposing label. Preview samples up to eight groups.

Matching edges cannot continue a motif: a bird cut at a join stays cut.
