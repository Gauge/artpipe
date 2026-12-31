---
audience: caller
covers: [tools/artpipe/multiview.py, tools/artpipe/view_check.py]
verified: 4f35f1ff4
---
# multiview: one subject from other angles
Read when: generating the sides and back of a subject from its front

Compare the inferred views for identity, missing parts and inconsistent geometry.

Fields and defaults: `./art describe multiview`.

Use a centered, full-length subject or prop seen from the front, cut out first with `cutout`. A side view comes back with a torn body, and a coloured background gets into every view.
The isolated CUDA worker runs MV-Adapter I2MV with an installed SDXL checkpoint and no ComfyUI custom nodes.
On Linux x86-64 with Python 3.12 and CUDA 12.8, run `tools/artpipe/install_multiview.sh` once in the runtime checkout. `./art models` prints the licences.

```sh
./art plan '{"goal":"multiview","input":"input/subject.png","views":8,"elevation":15,"seed":17}' --brief
./art make multiview '{"input":"input/prop.png","angles":[0,90,180,270],"resolution":768,"strength":1,"seed":17}'
./art run workflows/artpipe/multiview.json
```

- Use 2–16 evenly spaced `views` (default 4) or ordered `angles` in degrees. Zero faces the reference and 180 faces the back. Positive `elevation` looks down (−89 to 89).
- Set square `resolution` (256–1024 in steps of 64), reference `strength` (0–2), `steps`, `cfg` and optional `prompt` and `negative`. Select an SDXL profile with `model`.
- Every set is checked for a subject that touches the frame and for loose pieces the source does not have. A finding generates the set again with another seed, and smaller when it touched the frame. `tries` (1–3, default 3) limits this, and the best set is kept. `generation.seed` is the seed of the kept set, other sets stay in `tries/`.
- `check` in `frames.json` holds the findings, the free margin and `colour_change`: the share of each view's height in a material colour the front does not show there; shading does not count. From 10% it is a warning, not a reason to generate again. Naming the material of each part in `prompt` kept a wooden handle wooden in the back view.
- Each try runs the whole model. Check doctor for fit. Read actual timing and memory in `metrics`.
- Thin netting and very thin crossing parts can fail in every try. The warnings say so; wrong part counts, such as an extra leg, are not checked.
- `offload` defaults to `model`. Select `block` to stream blocks through VRAM.
- When VRAM is low, an idle ComfyUI that Artpipe started releases its cached weights first. `unload_idle:false` turns this off.
- `@views` supplies `frames.json` with angle order and GPU measurements. Use `@views/frames/0000.png` for one image or `@views/frames` for the whole sequence.
- The example feeds the sequence through `vid2sheet` with `alpha:"matte"` for per-view BiRefNet cutouts and a common ground anchor, then packs `atlas`. Check height, handedness, identity and inferred back details before shipping.

The sides and the back are guesses. For a character sheet use [refset](../../../tools/artpipe/capabilities/refset/README.md).
