---
audience: dev
covers: [tools/artpipe/textblock.py, tools/artpipe/capabilities/textblock/, eval/artpipe/blocks/textblock/]
verified: 4f35f1ff4
---
# Block: textblock
Read when: changing the textblock block (find and remove text) or its bench

`textblock.py` handles text finding, reading and removal. The suite measures detection separately from fill. Read the recognized string and inspect the mask. Removing lettering can leave fragments or damage surrounding texture.

Use `./art describe textblock --full` for the options and outputs.

Use `tools/dev/art-dev bench textblock --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
