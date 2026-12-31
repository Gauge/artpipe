# billboardfx

Bake six directional transmission maps, optical flow and soft depth for a particle atlas.

Supply an untrimmed single-page atlas with straight alpha and its sheet. Thickness approximates optical density through a slab. The positive and negative response maps store linear light by axis sign. Flow stores next-frame motion in pixels right and down. Use the depth fade formula and camera metres in `billboard.json`. Check loop wrap and layer intersections before use.

The [whole atlas job](../../../../workflows/artpipe/billboardfx.json) starts from procedural particles.

## Review

Check light reversal, flow at births and loop wrap, and intersection softness.

Run `./art describe billboardfx --full` for fields, defaults, outputs and requirements.
