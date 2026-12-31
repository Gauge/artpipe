---
audience: caller
covers: [tools/artpipe/qacheck*.py]
verified: 4f35f1ff4
---
# qacheck: which take is best
Read when: measuring several takes against limits

Run `./art run workflows/artpipe/qacheck.json` to compare two small procedural loops offline. For existing files, try
```sh
./art make qacheck '{"media":"image","takes":{"a":"input/a.png","b":"input/b.png"},"checks":{"seam":{"max":0.05},"stddev":{"min":0.01,"hard":true}}}'
```
Group takes of one brief by ID using paths, `$slots` or earlier step references. See `./art describe qacheck` for all metrics and options.
With no `checks`, valid takes tie at 1. Give each selected metric an inclusive `min`, `max` or both. Defaults are `weight=1` and `hard=false`.
The score is the weighted mean of `1 / (1 + distance outside limits)` in each metric’s units. A requested but unavailable measurement (`null`) fails its check and contributes zero.
`qacheck.json` lists issues per take. Ranking excludes invalid media and hard failures, then sorts by descending score and ascending ID. Inspector warnings are informational. No take is promoted.

- `image` metrics use 0–1. `seam` is the larger mean opposing-edge jump in premultiplied RGBA. Low maximum channel `stddev` suggests blank output. `halo` estimates bleed from mean RGB change between neighbors with different nonzero alpha. Dark outlines raise it too and a solid white border does not, so compare only takes of one subject and look at the edges.
- `alpha_coverage` and `edge_coverage` measure fractions above `alpha_threshold` (0) across the canvas and border. Border contact can indicate cropping. `clipped_rgb` is the fraction of visible pixels with any channel at 0 or 255.
- `frames` uses directories of same-size PNGs such as `@walk/frames`. Limits apply to every frame. `jitter_px` measures the largest consecutive shift in natural filename order using `anchor=centroid` (alpha-weighted) or `bottom-center`. It requires two or more frames with no empty masks.
- `audio` uses [wavcheck](wavcheck.md) on PCM16 WAV. Set `loop=true` for boundary jump or `bpm` for absolute drift in ms (4 beats per bar by default). `glb` uses [glbcheck](glbcheck.md) effective triangles and 0/1 action readiness. Incomplete or sparse topology gives null edge and degeneracy counts.
