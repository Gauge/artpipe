---
audience: caller
covers: [tools/artpipe/workbench/joints.py]
verified: unverified
---
# Join or separate named parts

Read when: joining parts or testing a known joint.

Use a [static GLB](3D-STATIC-INPUTS.md). Keep the complete `data` archive for restore. Recover accepts edited geometry whose ownership materials remain intact.

For separation, give a joint frame or a mesh witness and inspect the rest pose and both GLBs. Test the path separately.

[Archive and joint formats](../dev/3D-BUILDERS.md#split-fill-and-verify)

## Motion clearance

With `check3d` in `apart` mode, `leave` lists fixed parts. `remove` lists moving groups in order, each with `parts` and either `move_mm` or `screw`. A hinge uses `pitch_mm: 0` with `at_mm`, `axis` and `turns`. For one moving group, `options.pose: true` exports the checked final pose as GLB.
