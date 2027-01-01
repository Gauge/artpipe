---
audience: caller
covers: [tools/artpipe/workbench/verify_edit.py, tools/artpipe/workbench/joints.py, tools/artpipe/workbench/scene_peel.py]
verified: unverified
---
# Static 3D input and evidence limits

Read when: exporting inputs for static checks and edits.

Export an uncompressed, self-contained triangle GLB with unique active mesh names. Apply the intended pose to skinned or morphed assets. Keep the source scene separately. Skinning, morphs and scene metadata may not survive a static edit. Sheared transforms can prevent flattening.

[Coordinates and evidence formats](../dev/3D-BUILDERS.md#coordinates-and-input-files)
