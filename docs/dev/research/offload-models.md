---
audience: dev
covers: [tools/artpipe/model_profiles.py, tools/artpipe/placement.py]
verified: 33f852f9c
---
# Offload estimate inputs
Read when: checking the reference timing used by model profiles.

The transfer scenarios in `model_profiles.py` are estimates. The reference durations are 6.5 seconds for Klein, 40 for mesh, 3.5 for sound effects, and 2 for upscale. They describe the profile's reference workload and cannot be assumed for other variants, devices or inputs.

The estimate adds a working set to resident weights and uses a separate host-memory allowance. It models transfer for streamed weights under a fixed link assumption. Inspect the actual model and step with `./art describe KIND --full` and `./art doctor --job JOB --full`.

See the [caller offload guide](../../artpipe/OFFLOAD.md) for supported choices.
