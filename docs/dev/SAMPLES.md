---
audience: dev
covers: [tools/dev/samples*.py, eval/artpipe/samples/]
verified: 33f852f9c
---
# Sample reports
Read when: building or reviewing a sample report.

The sample runner reads one recipe per kind from `eval/artpipe/samples/`. Each report records input provenance, settings, run results and findings. The ledger records inputs used in earlier reports.

Use `tools/dev/art-dev samples --help` and the selected subcommand's help. Run from the worktree root. Use the [staged launcher](NVME-DEV.md) for a staged runtime.

- `check` validates recipes without running samples.
- `run` starts a new report. Use `--only KIND` to select kinds, `--n` for the count and `--seed` for a repeatable recipe selection.
- `resume` continues a report once the prior runner has stopped.
- `issues` lists findings. `replay REPORT SAMPLE` reruns one sample from its saved inputs and job for comparison.
- `page` checks the rendered report pages against a running gallery. See [Review gallery](GALLERY.md).

For stock inputs, set `ARTPIPE_SAMPLE_STOCK` to the stock database or set `ARTPIPE_DEV_ROOT` to the staging directory containing it. For configured remote lanes, use `--on LANE` and set `ARTPIPE_SAMPLES_GENERAL_LANE` if a lane may accept every kind.

An automated finding is evidence for review. Judge the requested result separately and record the mark on the sample. The [recipe contract](SAMPLE_RECIPES.md) and [3D input notes](SAMPLE_MODELS.md) describe inputs.
