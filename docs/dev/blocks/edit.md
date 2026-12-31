---
audience: dev
covers: [tools/artpipe/pixel_edits.py, tools/artpipe/visual.py, tools/artpipe/compose.py, tools/artpipe/repaint.py, tools/artpipe/edit_recipe.py, eval/artpipe/blocks/edit/, eval/artpipe/test_edit_block.py]
verified: 4f35f1ff4
---
# Block: edit
Read when: changing the instruction-edit step (`edit` with `klein` or `qwenedit`), its size and alpha finish, or its bench

Start at `pixel_edits.py`, `edit_recipe.py` and `visual.py`. Klein is the default for changing pictures. FLUX.3 is a named choice where offered, with commercial use of results limited to annual revenue below $5 million. A mask constrains where an edit can land. The bench checks preservation separately from whether the requested change appears. See [known issues](../KNOWN-ISSUES.md#draw-and-edit).

Use `./art describe edit --full` for the options and outputs.

Use `tools/dev/art-dev bench edit --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.

- **Preservation is measured on the pixels.** The input is the reference outside the named region; nothing is gated on similarity to the ideal edit, because a generative engine may legitimately draw the region differently (project decision, [DECISIONS.md](../../artpipe/DECISIONS.md)). <!-- policy -->
- `klein9b_masked`: FLUX.2 klein 9B, non-commercial weights; measured as a fact for the caller, never a default. <!-- policy -->
Never loosen a limit to make an engine pass: report the sensitivity. <!-- policy -->
