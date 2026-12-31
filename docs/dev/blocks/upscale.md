---
audience: dev
covers: [tools/artpipe/upscale.py, tools/artpipe/visual.py, tools/artpipe/refine.py, eval/artpipe/blocks/upscale/, eval/artpipe/test_upscale_block.py, workflows/artpipe/models/upscale.json, workflows/artpipe/models/hfa2k-plksr.json, workflows/artpipe/models/animesharp-rcan.json]
verified: f4ca6e35a
---
# Block: upscale
Read when: changing the upscale step, its engine choice or its bench

`upscale.py` selects resampling or model enlargement. `refine.py` handles tiled refinement. Look at `./art route upscale` for supported ways and local requirements. Compare fine lines, alpha and the output size.

Use `./art describe upscale --full` for the options and outputs.

Use `tools/dev/art-dev bench upscale --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.

- `animesharp-rcan` weights are CC-BY-NC-SA-4.0: opt-in only, through a caller's `variant`. <!-- policy -->
Never loosen a limit to make an engine pass: report the sensitivity as a fact. <!-- policy -->
