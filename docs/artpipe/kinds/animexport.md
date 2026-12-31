---
audience: caller
covers: [tools/artpipe/animexport*.py]
verified: 4f35f1ff4
---
# animexport: clips for an engine
Read when: exporting named clips from a sheet

Run `./art run workflows/artpipe/animexport.json` for an example with two clips from one particle sheet.
For an existing sheet, try `./art make animexport '{"input":"input/atlas.json","name":"Prop"}'`.
Use `@views/atlas.json` or a bundled `flipbook.json` with its sibling PNG. For a detached step use `"input":"@uv","image":"@views"`.
Export one sheet with untrimmed, unrotated frames. Multiple pages, trim offsets and rotated UVs cannot be represented by this layout.
Exports `sheet.png` and `animexport.json` (plus optional `animexport.tp.json` when `texturepacker` is set). Scale comes from the sheet unless you override `pixels_per_unit`. The fallback is 100 pixels per metre.
The JSON records the sheet fps and socket tracks in normalized top-left frame coordinates. Each timed key includes its sampled sockets.
Each clip records inclusive `from` and `to` frame indices, timed playback keys, loop and direction. Each frame has a pixel rectangle and a normalized pivot measured from the top left.
By default the entire sheet plays as one clip. Aseprite `frameTags` split it into zero-based inclusive ranges.
Use `@views/dirsprite.json` for per-clip loops, events and Blender-space motion (units and radians). Camera angle 0 maps to [0,-1] and 90 to [1,0].
Mirrored views expand the exported color sheet along its shorter axis. Their pivots are reflected and the original sheet stays untouched.
Override with `"clips":[{"name":"turn","from":0,"to":3,"direction":"east","vector":[1,0]}]`. Repeat a name with distinct vectors for a blend space.
Frame `tags`, `events` and `root_motion` deltas [dx,dy,dz,dyaw] travel with each timed key in `animexport.json`. Gameplay chooses how to apply them.
Run `./art bundle RUN motion` to stage all companions. Keep the files together and use a fresh destination for each import. See `./art describe animexport` for options.
