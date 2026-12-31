---
audience: dev
covers: [tools/artpipe/execution.py, tools/artpipe/detached_run.py, tools/artpipe/runs.py, tools/artpipe/job_queue.py, tools/artpipe/broker.py, tools/artpipe/broker_runner.py, tools/artpipe/render_lock.py, tools/artpipe/step_cache.py, tools/artpipe/artifacts.py, tools/artpipe/art_store.py, tools/artpipe/transients.py, tools/artpipe/acceptance.py, tools/artpipe/set_registry.py, tools/artpipe/srcreview.py, tools/artpipe/call_memory.py, tools/artpipe/callers.py, tools/artpipe/code_key.py, tools/artpipe/gpu_*.py, tools/artpipe/job_fit.py, tools/artpipe/job_timing.py, tools/artpipe/lease_*.py, tools/artpipe/run_cancel.py, tools/artpipe/step_measure.py, tools/artpipe/warm_worker.py]
verified: 5cb620e86
---
# Runs: execution, queue, caching and artifacts
Read when: changing run state, detached execution, queue admission, cancellation, caching or artifact references.

- `main.py` enters runs and `execution.py` dispatches steps. `runs.py` reads manifests and reports outputs; `artifacts.py` resolves references; `step_cache.py` manages reuse; `run_cancel.py` and `detached_run.py` handle cancellation and detached workers.
- `job_queue.py` manages saved jobs; `broker.py`, `broker_runner.py` and `render_lock.py` coordinate GPU tickets and leases; `gpu_cards.py`, `gpu_admission.py`, `gpu_wait.py`, `lease_ram.py` and `lease_eta.py` enforce device/host-memory constraints and estimate waits. Queue queries return snapshots that can change between reads.
- Memory declarations come from capability manifests (`resources.vram_mib`, `resources.ram_mib`), planning hooks and model records, which `job_fit.py` and the broker use for admission (`./art doctor --job JOB --full`). Keep free memory and total device capacity separate. When measuring memory, record workload, model and variant, device class, process and device peak, whether weights were already resident, and installed package and weight revisions, leaving margin for allocator behaviour and input differences.
- Keep model inference inside the lease, preserve completed steps across waits and recovery, and keep a run's selected device consistent through status and cancellation. Use `./art queue --help`, `./art status RUN` and `./art doctor --run RUN` ([Run jobs and review results](../../artpipe/RUNS.md)).
- `art_store.py` opens the project record store, `acceptance.py` checks outputs and `transients.py` manages temporary resources.
