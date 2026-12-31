---
audience: caller
covers: [tools/artpipe/execution.py, tools/artpipe/detached_run.py, tools/artpipe/runs.py, tools/artpipe/job_queue.py, tools/artpipe/broker.py, tools/artpipe/broker_runner.py, tools/artpipe/render_lock.py, tools/artpipe/step_cache.py, tools/artpipe/artifacts.py, tools/artpipe/residency.py, tools/artpipe/catalog_cli.py, tools/artpipe/comfy_reconcile.py]
verified: 7752c897f
---
# Runs
Read when: planning, running, recovering or delivering a job

## Plan and run

`./art plan JOB --save NAME` validates a JSON file, inline object or standard input (`-`). Supply one `goal` brief or a `steps` array. Pin seeds. Read `needs`, `estimated_seconds` and eligible `bundle` IDs. `--brief` hides step details. Saved jobs live in `data/artpipe/jobs/`. If a saved job, or a file or folder beside `art.py`, already has the name, the plan saves using a free name and reports `saved_as` and `save_note`.

Use [doctor and install preview](SETUP.md#check-a-job) before `./art run NAME`. Read the returned manifest path under `output/artpipe/RUN_ID/`. `--detach` lets the run outlive its shell and logs to `runner.log`. On `state: starting`, read its `log` and never start again. Follow `next`. `./art cancel RUN` addresses that run. Never clear another job. See `./art run --help` for cache, timeout, processor overlap and priority.

## Status and recover

`./art status MANIFEST` summarizes the run. Use `--wait` to wait for completion or action, `--max-bytes` to bound the summary, `--full` for the manifest, and `--outputs` for completed named outputs. `truncated` signals omitted fields. `queued` can mean the runner awaits its graphics processor lease. If a runner exits, status can report `interrupted`, `ok` if all steps finished, or `waiting` for an outstanding ComfyUI prompt.

Read the error, `error.log` and any `before_recover` advice. Follow the returned `collect` for a successful prompt that still needs collection. It can request `./art comfy reconcile MANIFEST` or `./art retry MANIFEST`. Follow `next` and `after_recover` when present. Otherwise `./art recover MANIFEST --save retry1` plans unfinished steps and pins completed ones. Run the saved name, or use `./art retry MANIFEST` for a direct retry that can reuse a succeeded prompt with an unchanged graph. A concurrent retry of the same run is refused. Keep the source runs.

## Reuse outputs

See [reuse outputs](CHAINING.md) for cross-run references, source checks and recovery after input changes.

## Queue

See [graphics processor tickets and saved jobs](QUEUE.md). Use `./art status RUN` for a run’s queue position.

## Bundles

`./art bundle MANIFEST ID…` stages eligible step IDs from the plan or status under `output/review/`. Reports stay in the run. A recovery bundle can include carried results and points to their source manifests. `review.json` records manifest and asset hashes, provenance, seeds and checks when provided.

Inspect staged files at target resolution and playback speed before marking each asset’s `reviewed` field `true`. Record `manual_edits`, `rights` and `defects` in `review.json`. Run `./art catalog index` again, then `./art catalog promote RUN/STEP --reviewer REVIEWER` to verify and promote the reviewed files.
