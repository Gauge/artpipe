---
audience: caller
covers: [tools/artpipe/qacheck*.py]
verified: 7752c897f
---
# qacheck: which take is best
Read when: measuring several takes against limits

Run `./art run workflows/artpipe/qacheck.json` for an offline procedural example, or pass existing files:

```sh
./art make qacheck '{"media":"image","takes":{"a":"input/a.png","b":"input/b.png"},"checks":{"seam":{"max":0.05},"stddev":{"min":0.01,"hard":true}}}'
```

Group comparable takes by ID using paths, `$slots` or `@references`. See `./art describe qacheck` for all metrics, defaults and options.

With no `checks`, valid takes tie at 1. Each metric takes inclusive `min`, `max` or both (`weight` defaults to 1, `hard` to false). Score is the weighted mean of `1 / (1 + distance outside limits)`; a requested `null` measurement fails its check and scores 0. `qacheck.json` lists issues per take, excludes invalid media and hard failures from `ranking`, and sorts by descending score then ascending ID. Warnings are informational and no take is promoted.

- **`image` (0–1):** `seam` is the larger opposing-edge premultiplied red-green-blue-alpha (RGBA) jump; low `stddev` flags blank output; `halo` estimates bleed across alpha edges (dark outlines raise it and solid white borders do not, so compare one subject and inspect edges); `alpha_coverage`/`edge_coverage` measure pixels above `alpha_threshold` (0; border contact can indicate cropping); `clipped_rgb` is the share of visible pixels with a colour channel at 0 or 255.
- **`frames`:** directory of same-size PNGs (`@walk/frames`); limits apply to every frame. `jitter_px` measures largest consecutive shift using `anchor` `centroid` or `bottom-center` (needs ≥2 frames with non-empty masks).
- **`audio`:** uses [wavcheck](wavcheck.md) on 16-bit pulse-code modulation (PCM16) WAV (`loop=true` for boundary jump; `bpm` with `beats_per_bar=4` for drift in ms).
- **`glb`:** uses [glbcheck](glbcheck.md) effective triangles and 0/1 `action_ready`; sparse topology leaves edge/degeneracy counts `null`.
