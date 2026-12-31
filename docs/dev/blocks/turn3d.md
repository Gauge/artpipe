---
audience: dev
covers: [tools/artpipe/turn3d.py, tools/artpipe/turn3d_mesh.py, tools/artpipe/capabilities/turn3d/, eval/artpipe/test_turn3d.py]
verified: 4f35f1ff4
---
# Block: turn3d
Read when: changing how a flat-lit picture is turned a little in 3D, or its mesh export

`turn3d.py` makes small perspective changes to a flat-lit figure. `turn3d_mesh.py` writes the mesh output. Larger angles expose guessed pixels and can stretch outlines. Check both directions with the actual asset.

Use `./art describe turn3d --full` for the options and outputs.
