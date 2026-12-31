# surfaceflow

Bake a periodic flow map, foam mask and two-phase surface loop.

Read when: baking a seamless periodic flow map, foam mask and two-phase animated surface loop on CPU.

## Usage

Supply a tiling `input` texture (or generate one with `tile`) plus either `arrows` (`[x, y, dx, dy]` in pixels per loop, right/down positive) or a sparse RGBA `paint` direction map (alpha = confidence). Optional grayscale `obstacles` (`128+` stays fixed) tapers nearby displacement so neither sampling phase leaks across the mask.

```sh
./art plan '{"goal":"surfaceflow","input":"input/water-tile.png","arrows":[[0,0,12,4]],"count":24,"fps":24}' --save water-flow
./art doctor --job water-flow
```

Or run the sample workflow with `./art run workflows/artpipe/surfaceflow.json`.

## Encoding, outputs and limits

- Writes `atlas.png`, `atlas.json` (pass `@asset/atlas.json` to `flipbook`), `velocity.png`, `foam.png` (normalized velocity change), `flow.json`, `preview.webp` and `frames/`.
- Decode linear velocity bytes as `(RG - 128) * range_px / 127` using `flow.json`.
- Mid-cycle phase blending lowers contrast by ~10% and doubles isolated strokes: use even textures and short arrows. Structural checks verify `periodic`, `no_leaks` and optional `max_border`.

## Review

Inspect the tiled loop at speed for stretch, edge jumps, obstacle leaks and pulsing.

Run `./art describe surfaceflow --full` for fields, defaults, outputs and requirements.
