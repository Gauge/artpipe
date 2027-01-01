---
audience: caller
covers: [tools/artpipe/execution.py, tools/artpipe/detached_run.py, tools/artpipe/runs.py, tools/artpipe/job_queue.py, tools/artpipe/broker.py, tools/artpipe/broker_runner.py, tools/artpipe/render_lock.py, tools/artpipe/step_cache.py, tools/artpipe/artifacts.py, tools/artpipe/residency.py, tools/artpipe/catalog_cli.py, tools/artpipe/comfy_reconcile.py]
verified: 7752c897f
---
# Runs
Read when: planning, running, recovering or delivering a job

## Plan and run

`./art plan JOB --save NAME` validates a JSON file, inline object or standard input (`-`). Supply one `goal` brief or a `steps` array. Pin seeds. Read `needs`, `estimated_seconds` and eligible `bundle` IDs in the plan. `--receipt` returns a short reply with the job path and next check. Saved jobs live in `data/artpipe/jobs/` inside the runtime home. If a saved job, file or folder already has the name, use the returned job name and follow `next`.

Use [doctor and install preview](SETUP.md#check-a-job) before `./art run NAME`. Save the returned manifest path. `--detach` lets the run outlive its shell and logs to `runner.log`. Follow `next` while it is starting or waiting. Use `./art cancel RUN` to cancel your run. See `./art run --help` for cache, timeout, processor overlap and priority.

## Review a finished stage

Open the returned files and record what you see or hear with `./art saw RUN/STEP 'what I noticed' --decision continue`. Use the reply’s viewer question if you cannot inspect the result. The measurements describe the output and it still needs review. Choose a follow-up order, fill its `?` values, and save it with `./art plan JSON --save NAME --receipt`. Use `accept` for a result ready to bundle or `stop` to leave it as is. `./art next RUN/STEP` also accepts the output path and `--full` gives the evidence and settings.

## Status and recover

`./art status MANIFEST` summarizes the run. A layer round at `needs_review` gives the missing areas and ready orders to pick or redraw. A pixel-identical picture is `unchanged`. Use `--outputs` for named outputs, `--full` for the manifest, and `--wait` for completion or action. `--max-bytes` bounds the summary and `truncated` signals omitted fields.

Read the reported failure and follow `next` after correcting its cause. `./art recover MANIFEST --save retry1 --receipt` plans unfinished steps and pins completed ones. When a source changed, the new plan command takes the original brief or job JSON on standard input. `./art retry MANIFEST` can reuse a succeeded prompt with an unchanged graph. Keep the source runs.

## Reuse outputs

See [reuse outputs](CHAINING.md) for cross-run references, source checks and recovery after input changes.

## Queue

See [graphics processor tickets and saved jobs](QUEUE.md). Use `./art status RUN` for a run’s queue position.

## Bundles

`./art bundle MANIFEST ID…` stages eligible step IDs from the plan or status under `output/review/` and returns the folder. A recovery bundle can include carried results and points to their source manifests. `--full` includes the inventory from `review.json`, which records manifest and asset hashes, provenance, seeds and checks when provided.

Inspect staged files at target resolution and playback speed before marking each asset’s `reviewed` field `true`. Record `manual_edits`, `rights` and `defects` in `review.json`. Run `./art catalog index` again, then `./art catalog promote RUN/STEP --reviewer REVIEWER` to verify and promote the reviewed files.
