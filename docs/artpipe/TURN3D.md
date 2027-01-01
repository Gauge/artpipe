---
audience: caller
covers: [tools/artpipe/turn3d.py, tools/artpipe/turn3d_mesh.py, tools/artpipe/capabilities/turn3d/]
verified: unverified
---
# Turn a flat-lit figure in 3D

Read when: turning flat-lit artwork.

Give the flat-lit manifest as `bundle`. Use `angles` for stills or `path: {}` for a looping clip. Named parts from `partsplit` can move separately.

Inspect occlusion at the requested angles. The mesh has yaw, pitch and combined sliders. Movement stays within the supported range of the input surface.
