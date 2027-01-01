---
audience: caller
covers: [tools/artpipe/workbench/photograph.py, tools/artpipe/workbench/apart_check.py, tools/artpipe/workbench/outline_check.py, tools/artpipe/workbench/finish_check.py, tools/artpipe/workbench/detail_check.py, tools/artpipe/workbench/match.py, tools/artpipe/workbench/agree.py, tools/artpipe/workbench/sides.py]
verified: unverified
---
# Check a 3D model against registered evidence

Read when: planning evidence and checking a model.

Choose a `check3d` mode for the evidence you have. Use the reported view, pixel or part to locate disagreements. [Preview](SHEET-PREVIEW.md) for a side-by-side view or [rank differences](DIFFERENCES.md).

For explicit motion, see [clearance and poses](3D-JOINTS.md#motion-clearance).

Movement checks build distance grids for parts whose bounds can meet at a sampled pose. `grid_budget_bytes` reports the allowance for cached grids and estimated construction workspace, up to a quarter of available host memory. `unchecked_pairs` lists pairs the check could not measure within that allowance. Review those pairs before relying on clearance. The verdict is `fail` when a failure is confirmed and `not checked` when unchecked pairs remain without a confirmed failure.

## Registered reference sheet

Keep the cameras and original images together. Generated views supply no independent shape evidence.

A complete outline verdict needs eight horizontal directions at 45° intervals, overhead and below, and raised bearings 45° and 225°. In `sheet_views.json`, give visible chords as occupied `section_rows_px` in each horizontal, overhead and below view. Add `section_columns_px` overhead and below.

[Native formats](../dev/3D-BUILDERS.md#coordinates-and-input-files)
