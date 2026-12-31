---
audience: dev
covers: [tools/artpipe/region_variant.py, tools/artpipe/capabilities/region_variant/, eval/artpipe/blocks/regionvariant/]
verified: f4ca6e35a
---
# Block: region_variant (registered variants of one region)
Read when: changing region variants, their registration, part cutting, checks or bench

`region_variant.run_variants` makes alternatives in a selected region and registers them to the source. `register` and `boundary` measure placement and seams. A new shape larger than the marked region can be cut off. The exact bench tests placement and compositing; check the generated content separately.

Use `./art describe region_variant --full` for the options and outputs.

Use `tools/dev/art-dev bench regionvariant --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
