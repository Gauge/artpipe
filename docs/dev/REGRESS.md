---
audience: dev
covers: [tools/dev/regress.py, tools/dev/regress_metrics.py, eval/artpipe/regress/]
verified: 783f00803
---
# Render regression
Read when: running or reviewing a render comparison.

Use `tools/dev/art-dev regress --list` to see available baselines and costs. Use `--case`, `--kind` or `--changed` to select work. The budget uses the estimated cost of cases and does not interrupt an active case.

The runner compares stable images and audio by decoded values. Variable results use reviewed thresholds for picture or audio metrics. A missing baseline is unreviewed. Use `--repeat` to get a second render for comparison.

Review the report and original outputs under `output/regress/` before recording an acceptance. `tools/dev/art-dev regress --help` documents the accepted case, run, reviewer and threshold arguments.
