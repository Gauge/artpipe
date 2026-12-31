# transition

Match action boundaries and bake a bridge sheet for ordered clip pairs.

Read when: finding best cut points and baking transition bridge frames between ordered pairs of straight-alpha, untrimmed equal-cell sprite clips on CPU.

## Usage

Supply at least two registered `clips` (`atlas.json` or `animmeta.json`), search `window` (`>= 1` frames from each end), bridge frame `count` (`>= 0`), and `method` (`crossfade` default, or `flow` to warp poses along dense optical flow).

```sh
./art plan '{"goal":"transition","clips":["input/idle/atlas.json","input/run/atlas.json"],"window":3,"count":2,"method":"flow"}' --save clip-bridges
./art doctor --job clip-bridges
```

Or run `./art run workflows/artpipe/transition.json`. Scores combine silhouette/ground-contact IoU and centroid velocity; optional `score_limit`, `max_missing`, `max_slip_px` and `max_doubles` enforce gates. Writes `transitions.json` and `bridges.png`.

## Review

Inspect exit and entry choices, ghosting, inferred foot contacts and repeated cues.

Run `./art describe transition --full` for fields, defaults, outputs and requirements.

## Known issues

- Dissimilar poses can leave a double edge during crossfade; try method flow and inspect bridges.png.
