---
audience: dev
covers: [tools/artpipe/capabilities/*/manifest.json, tools/artpipe/job_fit.py, tools/artpipe/model_records.py, tools/artpipe/broker_runner.py, workflows/artpipe/models/]
verified: 33f852f9c
---
# Memory declarations and measurements
Read when: tracing a fit estimate or changing a memory declaration.

Start with `./art doctor --job JOB --full` for fit on the current host. Read the step's declared need and the source of that estimate. Keep free memory and total device capacity separate.

- Capability manifests can declare `resources.vram_mib` and `resources.ram_mib`. Planning hooks can refine values based on the selected method. Model records supply pinned files and measured resource facts.
- `job_fit.py` estimates step requirements and selects supporting observations. The broker uses lease and memory facts for admission. Map those paths through [run execution](../map/runs.md).
- Report workload, model and variant, device class, process and device peak, and whether the model was already resident. Record the installed package and weight revisions. Keep a margin for allocator behavior and differences among inputs.
- For speech, see [Speech memory measurements](MEMORY-NEEDS-AUDIO.md). For reference offload estimates, see [Offload estimate inputs](offload-models.md).
