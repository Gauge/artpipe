---
audience: dev
covers: [tools/artpipe/ways.py, tools/artpipe/route_fields.py, tools/artpipe/main.py, tools/artpipe/job_fit.py, tools/artpipe/job_timing.py, eval/artpipe/test_caller_guidance.py]
verified: 4f35f1ff4
---
# Caller guidance
Read when: changing route, plan, doctor or describe responses.

Status: implemented with offline contract tests and a separate caller acceptance suite.

## Entry points

- `./art route` groups goals by what the caller wants. Named routes show ways, fields and host verdicts. The way carries its model or method, its limits and installation facts where available.
- `./art describe KIND` gives fields. `--full` gives expanded contracts and options. Keep common responses short enough for a caller to decide.
- `./art plan` expands a brief and returns steps, checks and outputs. `./art doctor --job JOB` checks the job on the current host. Give a reason with each fit verdict and name the missing requirement when one can be supplied.
- `./art host` provides device, memory and disk facts. `./art config` reports the current settings. `./art next` and `./art saw` support staged review.

## Maintaining the replies

`ways.py` formats routes and alternatives. `job_fit.py` and `job_timing.py` supply fit and time estimates. Keep measured values distinguishable from estimates, and make clear which step has unknown needs. Do not choose an alternative without the caller's instruction. When the goal itself is unsupported, return the nearest relevant route if there is one.

Use [acceptance scoring](../ACCEPTANCE-SCORING.md) to verify that a fresh caller can complete the decision path.
