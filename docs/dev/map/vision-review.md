---
audience: dev
covers: [tools/artpipe/fastdiag.py, eval/artpipe/fastdiag/, tools/artpipe/vlm_client.py, tools/artpipe/vision_detail.py, tools/artpipe/vision_findings.py, tools/artpipe/visual_review.py, tools/artpipe/picture_gate.py, tools/artpipe/reviewlog.py, tools/artpipe/reviewrank.py, tools/artpipe/qacheck.py, tools/artpipe/dircheck.py, tools/artpipe/checks/, tools/artpipe/diagnostics.py, tools/artpipe/dir_agree.py, tools/artpipe/fastdiag_*.py, tools/artpipe/glyphs.py, tools/artpipe/reply_text.py, tools/artpipe/standard_reviewer.py]
verified: 4f35f1ff4
---
# Vision review and QA
Read when: changing image diagnostics, QA, the vision client or ranked review.

- `fastdiag.py` and `fastdiag_*.py` measure image properties locally. `qacheck.py` and `dircheck.py` check delivered media. Shared measurement helpers live in `checks/`.
- `vlm_client.py` sends configured vision requests. `vision_detail.py` prepares whole images and detail views, and `vision_findings.py` structures findings. `visual_review.py` and `picture_gate.py` are review adapters.
- `reviewlog.py` records and caches reviews. `reviewrank.py` ranks candidates that pass measured gates. See [Checks and review](../process/WORKFLOW.md#checks-and-review) for policy.
