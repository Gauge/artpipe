---
audience: caller
covers: [tools/artpipe/workbench/part_edit.py, tools/artpipe/workbench/apart_check.py, tools/artpipe/workbench/complete.py, tools/artpipe/workbench/scene_peel.py, tools/artpipe/workbench/printprep.py]
verified: unverified
---
# Replace parts and materials

Read when: aligning donors or changing selected materials.

For a donor with several nodes, give `options.donor_part`. Supply a positioned donor or a joint frame, or use `options.fit_bounds: true` to stretch it independently along world axes. [Check fit and movement](3D-JOINTS.md#motion-clearance) separately from bounds.

In `material` mode, give a `material` object in the JSON file named by `spec`. To replace the selected node’s whole finish, supply four linear `baseColorFactor` values, `metallicFactor` and `roughnessFactor`, all in 0 to 1. To keep texture maps and limit the edit to a box, use a [regional material edit](3D-TEXTURED-EDITS.md). [Verify retained surfaces](VERIFY-3D-EDIT.md).
