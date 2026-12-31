---
audience: caller
covers: [tools/artpipe/interpolate.py, tools/artpipe/install_rife.py, tools/artpipe/rife_worker.py]
verified: 4f35f1ff4
---
# interpolate: in-between frames
Read when: making a clip or sequence smoother

Fields and defaults: `./art describe interpolate`.

```sh
./art setup --tools --stage rife
./art make interpolate '{"input":"input/frames","fps":12,"multiplier":2,"loop":true}'
```

`./art setup --tools --stage rife` installs the pinned Python 3.12 CPU worker under `packages/rife` and the Practical-RIFE 4.26 weights, a safetensors file, under `models/frame_interpolation`. `./art route interpolate`, `./art describe interpolate` and `./art plan` report `rife.rife_installed` and `rife.fallback` (`"none"`). `interpolate` runs Practical-RIFE 4.26 on the CPU and never falls back to frame blending; when RIFE is missing, execution stops with the setup command. RIFE shares motion across premultiplied color and alpha, returning straight RGBA with `frames.json`.
For PNG directories set source `fps` (default 24). Sequence metadata supplies fps, loop, blend and pivot. Choose `multiplier` (default 2) or a higher `target_fps`.
For N frames at ×M, open clips keep both endpoints in (N−1)M+1 frames. Loops interpolate last to first in NM frames without a duplicate endpoint. Fractional interval counts round to the nearest tick.

At a hard cut nothing is invented: the nearer frame is held, so that no ghost of both shots appears. This needs at least four frames and shots that differ in colour and layout. Two dark shots can look too much alike: smooth such shots one by one and join them with `videocut` afterwards.

Sparse effects can show split stars between frames.
