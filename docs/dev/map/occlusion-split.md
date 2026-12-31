---
audience: dev
covers: [tools/artpipe/occlusion_split.py, eval/artpipe/test_occlusion_split.py]
verified: 5cb620e86
---
# Local depth at an interrupted piece
Read when: checking visible crossing ownership before isolating a layer in [step 2](../../artpipe/SIX-STEPS.md).

## Entry point and contract

Call `occlusion_split.split_occlusion(rgb, object_mask, crossing_mask, *, support=None)` with an H×W×3 uint8 RGB array and two same-size boolean masks (object to complete first, potentially nearer crossing second). Keyword-only `support` is a same-size boolean valid-pixel mask (defaults to the full image). Inputs stay unchanged.

Returns a dict with boolean masks `front`, `behind` (`behind & ~front`), `hidden`, plus `status` (`"confirmed"`, `"uncertain"`, `"none"`) and `evidence` (`reason`, `overlap_px`, `candidates` with `[x, y, width, height]` boxes and exact `[row, start, exclusive_end]` runs):

- `confirmed`: locally supported crossing; subtract `front` from the object's visible mark, place `front` above and `behind` below, and keep `hidden` separate from observed pixels (footprint only, no hidden colour).
- `uncertain` / `none`: empty `front` and `hidden`; keep original marks and existing [peel](../../artpipe/PEEL.md) fallback.

## Limits and tests

Short tips, near-parallel edges, indistinguishable colours, crowded contacts, severe curvature and broad attachments can defeat detection; inspect uncertain regions and never treat diagnostic regions alone as permission to fill. Run `eval/artpipe/test_occlusion_split.py` via the `"$PY"` command in [developer guide](../README.md#environment).
