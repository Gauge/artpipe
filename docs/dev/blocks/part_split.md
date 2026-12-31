---
audience: dev
covers: [tools/artpipe/part_split.py, tools/artpipe/part_own.py, tools/artpipe/capabilities/partsplit/, eval/artpipe/blocks/partsplit/]
verified: f4ca6e35a
---
# Block: part_split (named sub-parts of a found element)
Read when: changing the fine part split, the whole-part step `partsplit`, the part tree or their bench

`part_split.py` splits regions within an element. `part_own.py` assigns masks to candidate whole parts. Hidden joints, overlapping limbs and small fingers are weak points. See [part levels](part_levels.md) for subject trees.

Use `./art describe partsplit --full` for the options and outputs.

Use `tools/dev/art-dev bench partsplit --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.

## Whole parts

The capability uses whole-part masks when building a part tree.
