---
audience: caller
covers: [tools/artpipe/catalog*.py, tools/artpipe/job_queue.py, tools/artpipe/main.py]
verified: 4f35f1ff4
---
# Asset catalog and saved-job queue
Read when: finding, accepting or queueing results

Both `catalog` and the saved-job queue use SQLite WAL at `data/artpipe/catalog.sqlite3`: the catalog uses the shared runtime home, while the saved-job queue and its logs belong to the checkout where the job was saved, so a second checkout cannot run it against different inputs. GPU broker commands (`queue list` and hexadecimal broker IDs) use `data/artpipe/broker.sqlite3` in the runtime home, or `data/artpipe/cuda-N/broker.sqlite3` for a secondary card.
Run `./art describe catalog` for fields. Each command prints one JSON object.

## Find a result

```sh
./art catalog index
./art catalog query --kind prop --goal sprite --seed 17 --review pending --limit 5
./art catalog show RUN/STEP
```

Index verifies completed step files under `output/artpipe`. Use the returned `RUN/STEP` ID.
Filters combine by exact match. Use `--model`, `--tag` or `--date YYYY-MM-DD` (UTC). Lists default to 10 rows, up to 100.
New plans retain the source brief. For older or explicit steps without one, the catalog shows the recorded step and uses its kind as the goal.

## Review and accept

1. Run `./art bundle RUN STEP`. Inspect the staged files at target resolution and playback speed.
2. In the returned `review.json`, record `manual_edits`, `rights`, `defects` and optional `tags` (an array of strings) on the asset. Set `reviewed` to `true` only after inspection.
3. Run `./art catalog index` again. The latest edited bundle entry matching the manifest digest supplies the review.
4. Run `./art catalog promote RUN/STEP --reviewer reviewer-name`. You can also record `reviewer` on the entry.

Promotion verifies the manifest, review and staged delivery against the original files. Acceptance stays in SQLite across re-indexing. Sources stay intact.

## Queue authorized jobs

Saved jobs have numeric IDs. The GPU broker uses 32-character hexadecimal IDs. Both accept `queue status ID` and `queue cancel ID`. Use `queue list` to see pending GPU jobs.

```sh
./art queue add data/artpipe/jobs/lantern.json --retries 1
./art queue status
./art queue run
./art queue status 1
```

`queue add` saves a validated snapshot. `queue run` works through jobs in order in the foreground, holding a separate queue lock (`queue.lock`) while individual runs take the render lock when they need the shared GPU, and using the configured ComfyUI endpoint when needed.
Use `./art queue cancel 1` for a waiting job. Inspect attempt logs and prompt history before `./art queue retry 1` on a failed job. One automatic retry is the default. `--retries` accepts 0 to 3.
After interruption, rerun `./art queue run`. The process lock releases on exit. The worker checks committed results and uses the recover planner for unfinished steps.
An interrupted step can restart from its beginning. Check unconfirmed ComfyUI submissions and interrupted Blender or Qwen processes before manual retry. The queue never clears prompts.
