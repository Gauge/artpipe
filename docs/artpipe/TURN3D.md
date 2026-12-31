---
audience: caller
covers: [tools/artpipe/turn3d.py, tools/artpipe/turn3d_mesh.py, tools/artpipe/capabilities/turn3d/]
verified: 3134dfa20
---
# Turning a picture a little in 3D
Read when: a flat picture should turn its head or body, for a clip or as a mesh with sliders

Turns a flat-lit figure, or its `turn` parts such as `head`, a little in 3D on the CPU. The paint stays, and the light can stay fixed.
Give `angles` for stills or `path: {}` for a looping clip (defaults: 20 degrees of yaw, 5 degrees of pitch, 2 degrees of camera move, 4 seconds at 24 fps).

Writes `preview.png`, `frames/`, `turn.json` and `mesh/`: `turn.glb` with the sliders `yaw`, `pitch` and `yaw_pitch` for Godot, and `mesh.json` with 3 × 3 keyforms for Live2D-like tools. Set `yaw_pitch` to the product of the other two.

It looks clean to about 20 degrees of yaw and 10 degrees of pitch, and to about 10–15 degrees where hair hangs behind a turning head. Whole parts from `partsplit` turn better than the bundle's own layers.

Fields, defaults and limits: `./art describe turn3d` and [turn3d contract](../../tools/artpipe/capabilities/turn3d/README.md). Pass the flat-lit manifest from [light_split](../../tools/artpipe/capabilities/light_split/README.md) as `bundle`.
