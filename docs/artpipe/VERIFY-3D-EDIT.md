---
audience: caller
covers: [tools/artpipe/workbench/verify_edit.py]
verified: unverified
---
# Verify a 3D edit

Read when: checking protected regions.

Compare two [static GLBs](3D-STATIC-INPUTS.md). Map every active mesh exactly once on each side and authorize local changes in `regions`. Each region needs a unique `id` and a `part` matching a part map ID. A provenance tag alone grants no change. A split or fill can supply its own verification order.

Read each channel's verdict and the first implicated triangle in `evidence`. Retessellation can fail. An unresolved protected texture remains unchecked.

[Part map and region schema](../dev/3D-BUILDERS.md#split-fill-and-verify)
