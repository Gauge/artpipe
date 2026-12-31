---
audience: caller
covers: [tools/artpipe/autotile*.py]
verified: eac92cad8
---
# autotile: map tiles whose edges join
Read when: building a terrain tile set

Check all joins in your map; even repeating swatches can produce visible seams.

Builds a `blob47` (default, 47-tile corner-gated blob) or `edge16` (16-tile Wang edge) tileset on CPU from matching-dimension `input` (base) and `transition` swatches plus optional grayscale `mask` (`workflows/artpipe/autotile.json` runs a full texture-to-tileset chain):

```sh
./art make autotile '{"input":"input/base.png","transition":"input/edge.png","mode":"blob47","tile_size":64,"corner_rule":"round"}'
./art make autotile '{"input":"input/base.png","transition":"input/edge.png","mode":"edge16","margin":2,"spacing":4,"extrude":true,"feather":"hard"}'
```

- Generate flat top-down swatches filling the frame edge-to-edge without isolated focal spots. `even_light: true` flattens lighting falloff on opaque swatches and rejects transparency or `mode: "custom"`. Use [phototile](../../../tools/artpipe/capabilities/phototile/README.md) to flatten lighting before setting custom signatures or to rectify a slanted shot.
- Key options (`./art describe autotile`): `mode`, `tile_size` (`N` or `[w, h]`), `margin`/`spacing`, `columns`, `corner_rule` (`round`/`square`/`bevel`), `border` (`(0, 0.5]`, default `0.25`), `feather` (`smooth`/`linear`/`hard`; omitted picks `hard` when both swatches measure as pixel art, else `smooth`, while an explicit non-hard choice on pixel art warns without overriding), `extrude` (requires `margin >= 1`, `spacing >= 2`), `name`, `preview`.
- Writes `tileset.png`, `autotile.json` (256-entry `mask_to_tile` clockwise `[N, NE, E, SE, S, SW, W, NW]`), and optional `preview.png`.

## Alternate tiles against supplied edges

Set `signatures` to build named four-sided combinations (`mode: "custom"`, matching source sizes, tiles >= 5×5):

```json
{"goal":"autotile","input":"center.png","transition":"ground.png","seed":17,
 "edge_sources":{"path":{"input":"neighbor.png","side":"E"}},
 "signatures":[{"edges":{"N":"transition","E":"path","S":"transition","W":"path"},"mask":"stripe.png","variants":3}]}
```

- Edge labels `base`/`transition` sample the primary swatches; other labels read `edge_sources` (`side` defaults to `N` horizontally, `W` vertically). Custom masks mix interiors (white = `input`, black = `transition`, default white) and can be overridden per signature or per explicit variant list (`variants` integer generates wrapped offsets).
- Two outer pixels stay fixed; `hard` feather uses nearest resampling. Check `corner_overrides` where 2×2 corners disagree and inspect joins for mirrored texture. `edge_checks` verifies all equal-label E/W and S/N pairs at native and half size (any mismatch fails the step). Matching edges cannot continue a severed motif across a join.
