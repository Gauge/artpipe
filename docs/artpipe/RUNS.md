---
audience: caller
covers: [tools/artpipe/execution.py, tools/artpipe/detached_run.py, tools/artpipe/runs.py, tools/artpipe/job_queue.py, tools/artpipe/broker.py, tools/artpipe/broker_runner.py, tools/artpipe/render_lock.py, tools/artpipe/step_cache.py, tools/artpipe/artifacts.py, tools/artpipe/residency.py, tools/artpipe/catalog_cli.py, tools/artpipe/comfy_reconcile.py]
verified: 4f35f1ff4
---
# Runs
Read when: planning, running, recovering, chaining or bundling jobs

## Plan and run
`./art plan JOB` validates a job without executing it: it reports `needs` (the backends its steps use), `estimated_seconds` and the `bundle` IDs it can stage. Without `--brief` it also lists each step's `outputs` by name, type and step-relative path, where an empty primary `path` means the renderer supplies the name; `--brief` gives a step count and adds `costs` when the job selects model profiles. Pin each step's seed before running. Supply either a `goal` brief or a `steps` array.

`./art run JOB` accepts a JSON file under the project root, inline JSON or `-` for stdin. Saved names resolve under `data/artpipe/jobs` in the runtime home. A missing or changed weight can stop the run with `code: missing_dependencies`, the affected files in `missing`, and `fix_cmd` when a repair is known. The runner writes JSON progress events to stderr and checkpoints the manifest before each step and after each completed step. `--cache` reuses plugin outputs with known backend versions and self-contained inputs; `--overlap-cpu` runs an independent CPU step beside a ComfyUI step (`can_overlap`). `make` and `retry` also take `--overlap-cpu`.

`--detach` answers once the run has a manifest, returning `next` and `cancel` (`./art cancel RUN`). The run outlives your shell and logs to `runner.log`. On `state: starting`, read its `log` and never start again. Follow `next` until the run finishes or asks for action, or cancel only that run with `./art cancel RUN`.

The manifest lives at `output/artpipe/RUN_ID/manifest.json`. Its `state` is `running`, `ok`, `failed`, `waiting` when a step errors while its last ComfyUI prompt is still in flight (`prompt_on` marks the graph before it posts), or `interrupted` when SIGTERM, SIGINT or SIGHUP stops the runner. `record_interruption` writes the signal name, time and current step into the manifest and `error.log`. Steps that check model pins record the elapsed verification time as `model_verification_seconds`.

`--save NAME` writes `data/artpipe/jobs/NAME.json` and fails with a free alternative name when that file exists. `--brief` omits plan and recovery step details. `--priority N` orders the GPU queue (higher first, default 2). `--timeout N` limits the local wait for ComfyUI or Qwen in seconds (default unlimited). When a ComfyUI prompt keeps running past that limit, the step reports `waiting`.

## Status and recover
`./art status MANIFEST` summarizes the run. Use `--max-bytes` to set the compact summary budget (minimum 256). The default summary budget is 2,048 bytes, with extra room for picture guidance when it fits. Check `truncated` for omitted summary fields. `--full` returns the manifest. `--outputs` lists named and typed outputs. `./art next RUN/STEP`: what a picture allows.

`./art status RUN --wait [SECONDS]` waits up to `SECONDS` (default 90) or until a run finishes or needs action. Stderr explains the wait. Follow `next`. Bound repeated progress with `--max-bytes 1024`.

Status detects an orphaned run by its owner process (`runs.Run.runner_exited`): `interrupted` for a dead owner, `queued` for a runner awaiting its broker lease, and a live ComfyUI prompt can still show `waiting` after the local runner exited. `runner.alive` is true for a local PID with matching start stamp, false for a confirmed exit, null when unknown. When the last prompt has finished, status adds `prompt_status` and a `collect` command: `./art comfy reconcile MANIFEST`, or `./art retry MANIFEST` when the step needs the runner to finish collecting. Status asks only the ComfyUI that drew the run, for about 2 s in all. `server` names it; `server_notice` says why the saved state is shown instead.

When a run fails, `./art status MANIFEST` gives the error and `error.log` path. `./art recover MANIFEST --save retry1` plans unfinished steps and pins completed ones; changed linked files repeat affected steps, edited finished inputs keep their result with a note, and a changed pending source is refused. `./art retry MANIFEST` runs them, reusing a succeeded prompt when its graph is unchanged. A second retry of the same run at the same time ends and names the first (`runs.Run.sole_retry`).

## Reuse outputs

See [chaining](CHAINING.md) for names, types, cross-run references and source reviews.

## Queue

See [GPU and saved-job queues](QUEUE.md). Use `./art status RUN` to find a run's
GPU queue position or `./art describe catalog` for saved-job commands.

## Bundles
Use `./art bundle MANIFEST ID…` to stage deliverables into `output/review/`; reports stay with the run. It copies the selected deliverables and writes `review.json` with state, manifest path and SHA-256, warnings, and hashed asset files. Each asset row has `id`, `kind`, `seed` and, when present, `batch_size`, `look_hash`, `look_overrides`, `checks`, `provenance` and cross-run `origins`. Step IDs must be unique and deliverable; errors list eligible IDs.

Set `reviewed` to `true` only after inspecting the staged files at target resolution and playback speed. Record `manual_edits`, `rights` and `defects` in the `review.json`, run `./art catalog index` again (it keeps the most recently edited entry per result, `catalog._reviews`), then `./art catalog promote RUN/STEP --reviewer reviewer-name` to verify and promote the staged files.

The retry job lists carried step IDs beside new ones, so one bundle can hold both; each carried asset links to its source manifest. Keep the source runs: a retry writes to its own new run folder.
