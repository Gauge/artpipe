---
audience: dev
covers: [tools/artpipe/main.py, tools/artpipe/model_tuner.py, tools/artpipe/tune_tasks.py, tools/artpipe/tune_sweep.py, tools/artpipe/model_profiles.py, tools/artpipe/repro_canary.py]
verified: 5cb620e86
---
# Caller-triggered model tuning
Read when: changing tuning, model comparisons or how promoted profiles are applied.

Status: tuning, sweep and drift checks are opt-in.

- **Tools never make hardware, offload, variant, or precision decisions.** <!-- policy -->
- **Grouped by model, resumable, zero agent image looks.** <!-- policy -->

`model_tuner.py` builds candidate settings and scores on the chosen known-answer checks. Compare settings on the same prompts, input bytes and seeds. Keep a separate profile for each model and configuration. `model_profiles.py` applies promoted sampling values during planning.

Use `./art tune --help` to select the operation. `--plan-only` estimates a tuning run without generating, and `--offline` skips live priors. `--describe-sweep` lists sweep task fields and checks. `--sweep` with `--dry-run` validates the grouped plan. Use the resulting task evidence only for the inputs and model tested. Inspect the resource estimate before a measured run.

`repro_canary.py` checks whether an existing recorded configuration reproduces comparable results. Record the exact weight revision, sampling options, output check and device when reporting drift.
