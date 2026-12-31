---
audience: caller
covers: [tools/artpipe/animexport*.py]
verified: eac92cad8
---
# animexport: clips for an engine
Read when: exporting named clips from a sheet

Run `./art run workflows/artpipe/animexport.json` for a two-clip example, or export an existing sheet:

```sh
./art make animexport '{"input":"input/atlas.json","name":"Prop"}'
```

Supply `@views/atlas.json`, a bundled `flipbook.json` with its companion PNGs, or `"input": "@uv", "image": "@views"` for a detached single-page sheet. Artpipe restores trimmed or rotated frames and combines packed pages using the source metadata and every referenced page. The reconstructed sheet can be at most 16,384 pixels on either axis.

Writes `sheet.png` and `animexport.json` (plus optional `animexport.tp.json` when `texturepacker` is set). Scale inherits from the sheet or `pixels_per_unit` (default `100` px/m). The JSON records sheet `fps`, top-left pixel frame rectangles, normalized top-left pivots, and per-key sampled sockets, `tags`, `events` and `root_motion` (`[dx, dy, dz, dyaw]`).

By default the whole sheet is one clip (Aseprite `frameTags` split it into zero-based inclusive ranges). With `@views/dirsprite.json`, camera angle `0` maps to `[0, -1]` and `90` to `[1, 0]`; mirrored views expand `sheet.png` along its shorter axis with reflected pivots while leaving the source sheet untouched. Override clips with `"clips": [{"name":"turn","from":0,"to":3,"direction":"east","vector":[1,0]}]` (repeat a name with distinct vectors for a blend space).

Stage all companions together with `./art bundle RUN motion` into a fresh destination. See `./art describe animexport` for all options.
