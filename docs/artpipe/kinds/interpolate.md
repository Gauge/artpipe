---
audience: caller
covers: [tools/artpipe/interpolate.py, tools/artpipe/install_rife.py, tools/artpipe/rife_worker.py]
verified: 7752c897f
---
# interpolate: in-between frames
Read when: making a clip or sequence smoother

Fields and defaults: `./art describe interpolate`.

```sh
./art setup --tools --stage rife
./art make interpolate '{"input":"input/frames","fps":12,"multiplier":2,"loop":true}'
```

`./art setup --tools --stage rife` installs the pinned Python 3.12 processor worker under `packages/rife` and Practical-RIFE 4.26 safetensors weights under `models/frame_interpolation`. `./art route interpolate`, `./art describe interpolate` and `./art plan` report `rife.rife_installed` and `rife.fallback` (`"none"`). `interpolate` runs Practical-RIFE 4.26 on the processor and never falls back to frame blending; when missing, execution stops with the setup command. Motion is shared across premultiplied colour and alpha, writing straight red-green-blue-alpha (RGBA) and `frames.json`.

Set source `fps` (default 24) for PNG directories; sequence metadata supplies `fps`, `loop`, `blend` and `pivot`. Choose `multiplier` (default 2) or a higher `target_fps`. For `N` frames at `×M`, open clips keep both endpoints in `(N-1)M + 1` frames; loops interpolate last to first in `NM` frames without duplicating endpoints.

Hard cuts hold the nearer frame instead of ghosting (needs ≥4 frames with distinct colour and layout). Smooth dark shots separately and join them with `videocut`. Sparse particle effects can split between frames.
