---
audience: dev
covers: [tools/artpipe/part_levels.py, tools/artpipe/part_joints.py, tools/artpipe/part_trees.py]
verified: 4f35f1ff4
---
# Block: part_levels (hands, feet, face parts and fingers)
Read when: changing how limbs, hands, faces and fingers are cut, the two-signs rule or the part trees

`part_levels.py` walks subject trees in `part_trees.py` and uses joint evidence from `part_joints.py`. Fine parts depend on the larger parts being identified. See [part splitting](part_split.md) for the capability entry point.

Use `./art describe partsplit --full` for the options and outputs.

Use `tools/dev/art-dev bench partsplit --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
