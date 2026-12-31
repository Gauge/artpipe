---
audience: dev
covers: [tools/artpipe/execution.py, tools/artpipe/detached_run.py, tools/artpipe/runs.py, tools/artpipe/job_queue.py, tools/artpipe/broker.py, tools/artpipe/broker_runner.py, tools/artpipe/render_lock.py, tools/artpipe/step_cache.py, tools/artpipe/artifacts.py, tools/artpipe/art_store.py, tools/artpipe/transients.py, tools/artpipe/acceptance.py, tools/artpipe/set_registry.py, tools/artpipe/srcreview.py, tools/artpipe/call_memory.py, tools/artpipe/callers.py, tools/artpipe/code_key.py, tools/artpipe/gpu_*.py, tools/artpipe/job_fit.py, tools/artpipe/job_timing.py, tools/artpipe/lease_*.py, tools/artpipe/run_cancel.py, tools/artpipe/step_measure.py, tools/artpipe/warm_worker.py]
verified: 4f35f1ff4
---
# Runs: execution, queue, caching and artifacts
Read when: changing run state, detached execution, admission, cancellation, caching or artifact references.

- Start at `main.py` for run entry points and `execution.py` for step dispatch. `runs.py` reads manifests and reports outputs. `artifacts.py` resolves references. `step_cache.py` handles reuse. `run_cancel.py` and `detached_run.py` manage cancellation and detached workers.
- `broker.py` coordinates GPU tickets. `broker_runner.py` and `render_lock.py` cover leases. `gpu_cards.py` maps device settings. `gpu_admission.py`, `gpu_wait.py`, `lease_ram.py` and `lease_eta.py` cover admission and wait facts.
- `art_store.py` opens the project record store. `acceptance.py` checks outputs and `transients.py` manages temporary resources. Use [Run jobs and review results](../../artpipe/RUNS.md) for the caller flow.
