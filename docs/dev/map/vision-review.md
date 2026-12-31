---
audience: dev
covers: [tools/artpipe/fastdiag.py, eval/artpipe/fastdiag/, eval/artpipe/test_fastdiag.py, tools/artpipe/vlm_client.py, tools/artpipe/vision_detail.py, tools/artpipe/vision_findings.py, tools/artpipe/visual_review.py, tools/artpipe/picture_gate.py, tools/artpipe/reviewlog.py, tools/artpipe/reviewrank.py, tools/artpipe/qacheck.py, tools/artpipe/dircheck.py, tools/artpipe/checks/, tools/artpipe/diagnostics.py, tools/artpipe/dir_agree.py, tools/artpipe/fastdiag_*.py, tools/artpipe/glyphs.py, tools/artpipe/reply_text.py, tools/artpipe/standard_reviewer.py]
verified: 5cb620e86
---
# Vision review and QA
Read when: changing image diagnostics, QA, the vision client or ranked review.

- `fastdiag.py` (`GROUPS`) and `fastdiag_*.py` run local `./art inspect --diag` measurements; `qacheck.py`, `dircheck.py` and `checks/` verify delivered media. Keep units, sample provenance and missing-evidence reasons intact, keep model-backed checks separate from basic diagnostics, and validate range changes against `eval/artpipe/fastdiag/`.
- `vlm_client.py` sends vision requests; `vision_detail.py` prepares whole images and crops; `vision_findings.py` structures findings; `visual_review.py`, `picture_gate.py` and `standard_reviewer.py` adapt review modes.
- `reviewrank.py` ranks gate-passing candidates under the configured review policy and `reviewlog.py` caches verdicts. Keep requested changes, measured results and advisory verdicts distinct — never let advisory review overwrite a technical failure ([Checks and review](../process/WORKFLOW.md#checks-and-review)).
