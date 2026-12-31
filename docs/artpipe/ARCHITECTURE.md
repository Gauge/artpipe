---
audience: caller
covers: [tools/artpipe/registry.py, tools/artpipe/artifacts.py, tools/artpipe/acceptance.py]
verified: 7752c897f
---
# How Artpipe runs and keeps results
Read when: a run, check or reused result behaves unexpectedly

## Execution and acceptance

A brief expands to ordered steps with [typed output references](CHAINING.md). The runner creates step folders, checkpoints inputs and outputs, and records backend logs or prompt evidence.
Never clear another job. <!-- policy -->

Execution and active output checks must both pass. Default integrity checks inspect non-emptiness, decoding and finite values. A measured limit becomes active when supplied, including zero. Skipping a gate does not waive renderer file requirements or a companion’s schema. Missing, invalid or errored measures fail an active check. Failure preserves diagnostics and keeps that step out of dependent work, cache publication and delivery. Verified successful steps remain eligible. See [checks](CHECKS.md), [media health](CHECKS.md#media-health) and [recovery](RUNS.md#status-and-recover).

## Shared storage and reuse

Code, recipes and ordinary inputs belong to the checkout. [Shared runtime folders](WORKTREE.md) hold saved plans, runs, staged review copies, locks and cache. An ambiguous run ID requires its manifest path.
Never migrate or overwrite accepted takes. <!-- policy -->

Reuse across runs verifies the selected files. `./art run JOB --cache` can reuse eligible plugin results keyed by step options, input contents and dependencies. A hit copies verified files into the run and applies the output checks there. Review decisions belong to the individual run.

## Model registry

Read [model terms and placement](MODELS.md) before choosing a model. Artpipe joins reviewed terms to locked bytes by file digest and includes transitive dependencies and verified upstream models in provenance. The installer, doctor and runner use the selected job’s dependencies. A plug-in’s `install_options()` can describe additional choices. See [selected weight installation](COMPATIBILITY.md#installing-only-the-selected-weights) and [supplied graphs](COMFY.md#supplied-graphs).
