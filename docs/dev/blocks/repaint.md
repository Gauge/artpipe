---
audience: dev
covers: [tools/artpipe/repaint.py, tools/artpipe/element_crop.py, tools/artpipe/extend_layer.py, tools/artpipe/capabilities/repaint/, eval/artpipe/blocks/repaint/, eval/artpipe/blocks/extend/, tools/artpipe/extend_blend.py]
verified: 4f35f1ff4
---
# Block: repaint
Read when: changing the repaint block (inpaint and extend), its crop helpers or its bench

`repaint.py` handles masked repainting and extension. `element_crop.py`, `extend_layer.py` and `extend_blend.py` handle local scale, layer reach and joining. Klein is the default editing model. Choose FLUX.3 by name only where the route allows it. Commercial use of its results requires annual revenue below $5 million. The repaint and extend suites look for changes outside the target and gaps at the join.

Use `./art describe repaint --full` for the options and outputs.

Use `tools/dev/art-dev bench repaint --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.

  `restoration_cosine` (DINOv3 crop cosine to the known answer) is advisory (`ADVISORY` in `eval/artpipe/blocks/repaint/suite.py`), by project decision: an erased region has no single right content, so on model outputs its range overlaps the planted defects (see [DECISIONS.md](../../artpipe/DECISIONS.md)). <!-- policy -->
