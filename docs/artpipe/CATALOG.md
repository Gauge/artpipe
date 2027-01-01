---
audience: caller
covers: [tools/artpipe/catalog*.py, tools/artpipe/job_queue.py, tools/artpipe/main.py]
verified: 7752c897f
---
# Asset catalog and saved-job queue
Read when: finding, accepting or queueing results

`./art describe catalog` lists fields and selectors. The asset index is in the shared runtime. Saved-job queues and logs belong to the checkout where each job was queued. Graphics processor tickets use the shared broker. See [queue selectors and priority](QUEUE.md).

## Find a result

```sh
./art catalog index
./art catalog query --goal sprite --review pending --limit 5
./art catalog show RUN/STEP
```

Index verifies completed files. Use the returned `RUN/STEP` ID. Query filters combine by exact match. When a run has no saved brief, the catalog uses the step kind as the goal.

## Review and accept

Follow [bundle and promotion](RUNS.md#bundles). In `review.json`, use `tags` for optional search labels and `reviewer` for the reviewer, or pass `--reviewer` to promote. Index uses the last edited bundle entry matching the manifest digest. Promotion verifies the manifest, review and staged files against the original. Acceptance survives re-indexing.

## Queue authorized jobs

`./art queue add JOB` saves a validated snapshot. `./art queue run` processes it under a queue lock, with a separate reservation for card work. `./art queue status NUMBER` lists each attempt and its log. `./art queue cancel NUMBER` applies to waiting saved jobs. Inspect the log and resolve unknown prompt state or interrupted Blender and Qwen voice processes before manual retry. After interruption, rerun `./art queue run` to pick up work. The worker uses recorded results and may restart an incomplete step from the beginning. Never clear another job.
