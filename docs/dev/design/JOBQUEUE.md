---
audience: dev
covers: [tools/artpipe/broker.py, tools/artpipe/job_queue.py, tools/artpipe/broker_runner.py, tools/artpipe/gpu_admission.py, tools/artpipe/gpu_cards.py, tools/artpipe/lease_ram.py, tools/artpipe/lease_eta.py, tools/artpipe/main.py]
verified: 4f35f1ff4
---
# Job queue and GPU admission
Read when: changing tickets, device selection, memory waits or status.

Status: implemented. Queue queries expose snapshots, so positions and estimates can change between reads.

`job_queue.py` handles saved job submission. `broker.py` coordinates tickets and leases. `gpu_cards.py` resolves device selection. `gpu_admission.py` and `lease_ram.py` handle device and shared host-memory constraints. `lease_eta.py` estimates waits from recorded leases.

Keep model inference inside the lease and preserve completed steps when waiting or recovering. Keep a run's chosen device consistent through status and cancellation. See [run execution](../map/runs.md) for the components that update a manifest.

Use `./art queue --help` for submission options, `./art status RUN` for the current run state, and `./art doctor --run RUN` for the run's requirements and queue facts. When a job needs action, read the reason before changing a setting or retrying.
