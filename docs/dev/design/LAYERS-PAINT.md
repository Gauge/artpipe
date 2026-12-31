---
audience: dev
covers: [tools/artpipe/layer_paint.py, tools/artpipe/layer_fill_shared.py, tools/artpipe/draft_join.py, tools/artpipe/layer_fill_check.py, tools/artpipe/layer_check.py, tools/artpipe/layer_cleanup.py, tools/artpipe/joint_guard.py]
verified: 33f852f9c
---
# Hidden paint and checks
Read when: changing layer completion, rest checks or motion review.

Status: layer completion, join measurements and preview checks are implemented. Results need review on the actual input.

The caller chooses how to build a proposal. `layer_fill_shared.py` prepares model candidates and `draft_join.py` joins candidate paint with the source. `layer_fill_check.py` measures clues like boundary changes. A low error at the join cannot establish what belongs in a fully hidden region. Keep candidates available until the caller selects one.

`layer_cleanup.py` handles the resting composite. `layer_check.py` measures rest and move cases and writes findings by layer. Compare the untouched surfaces against the source and inspect the revealed material, including rim colour, holes and joint seams. `joint_guard.py` has helpers for gaps near moving joints.

Use fixed source pictures and seeds when comparing methods. A known-answer layer set can measure hidden pixels directly. For a source without an answer key, preserve every candidate and report which pictures failed.

## Figure trial design

| Question | Trial | Judge | Proposed minutes |
|---|---|---|---|
| Does one-view undressing hold when small, seated, turned, covered or in a pair? | 6 figures, 3 garments, 2 engines, 2 seeds | garment gone, outline moved, same person | 20 |
