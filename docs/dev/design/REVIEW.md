---
audience: dev
covers: [tools/artpipe/qacheck.py, tools/artpipe/visual_review.py, tools/artpipe/reviewrank.py, tools/artpipe/reviewlog.py, tools/artpipe/fastdiag.py, tools/artpipe/standard_reviewer.py]
verified: 33f852f9c
---
# Review design
Read when: changing measurements, image review or candidate selection.

Status: implemented as separate measurement, advisory review and ranked selection paths.

Keep the requested change, the measured result and the reviewer verdict distinct. Technical checks can compare masks, alignment, files or the pixels outside an edit. Use [fast diagnostics](FASTDIAG.md) for single-image measurements and [vision review](../map/vision-review.md) to find the review entry points.

`reviewrank.py` takes measured gate results and orders gate-passing candidates. It calls the reviewer according to the configured review policy. `reviewlog.py` records review keys and results for reuse. Do not use the advisory reviewer to overwrite a technical failure.

Preserve accepted inputs and outputs. Record what the reviewer saw, which run and take they judged, and where the defects are. The [work and review process](../process/WORKFLOW.md#checks-and-review) describes the rules for an independent check.
