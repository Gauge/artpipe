---
audience: caller
covers: [tools/artpipe/workbench/inside/precision.py, tools/artpipe/workbench/inside/solid_geometry.py, tools/artpipe/workbench/inside/solid_mesh.py]
verified: unverified
---
# Make precision solids

Read when: exporting measured CAD parts.

On x86-64 Linux, `./art setup --tools --stage cad` installs the pinned CAD environment. Use [a CAD script](WORKBENCH-BUILD.md) to export named build123d solids. Give measured datums, tolerances and an inspection plan. Record calibrated readings with `measure3d` in `intake` mode. Check the reloaded STEP and mesh against the measurements.

[Precision export formats](../dev/3D-BUILDERS.md#build-and-finish)
