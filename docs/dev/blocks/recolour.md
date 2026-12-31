---
audience: dev
covers: [tools/artpipe/recolour.py, tools/artpipe/capabilities/recolour/, eval/artpipe/blocks/recolour/]
verified: f4ca6e35a
---
# Block: recolour
Read when: changing the recolour block or its bench

`recolour.py` handles deterministic colour mapping, shifting, locking, quantization and keying. Use a mask to limit the operation. Compare the selected area and the pixels outside it. The exact bench includes masks and palette checks.

Use `./art describe recolour --full` for the options and outputs.

Use `tools/dev/art-dev bench recolour --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.

Automated runs rely on measured checks rather than manual image inspection. <!-- policy -->
